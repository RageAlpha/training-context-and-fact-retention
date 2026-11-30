from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import t
from pairs import summarize

HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"
STEPS=list(range(0,129,8))


def area(curves,key):
    a=np.array([curves[str(s)][key] for s in STEPS])
    return ((a[1:]+a[:-1])/2).mean()


def save(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows,summary=[],[]
    replay=np.zeros(2)
    for cut,first in ((320,8401),(192,8501)):
        group=[]
        for s in range(first,first+8):
            by_arm={}
            keys=("binding","double_correct","gold","swapped","divergence")
            initial=None
            for arm in ("control","prediction","joint"):
                raw=json.loads((OUT/f"{s}-{arm}-pairs.json").read_text())
                with np.load(OUT/f"{s}-{arm}.npz") as data:
                    pairs=data["pairs"]
                    full=data["full"]
                    div=data["divergence"]
                    np.testing.assert_array_equal(data["steps"],STEPS)
                    assert full.shape==div.shape==(17,len(pairs),4)
                    if initial is None:
                        initial=(pairs,full[0],div[0])
                    else:
                        np.testing.assert_array_equal(pairs,initial[0])
                        np.testing.assert_allclose(full[0],initial[1],atol=1e-5,rtol=0)
                        np.testing.assert_allclose(div[0],initial[2],atol=1e-5,rtol=0)
                    for i,step in enumerate(STEPS):
                        check=summarize(full[i],div[i])
                        assert all(abs(check[k]-raw["curves"][str(step)][k])<1e-8 for k in keys)
                replay=np.maximum(replay,abs(np.asarray(raw["replay_delta"])))
                by_arm[arm]=raw
            base=by_arm["control"]
            row=dict(seed=s,cut=cut,pairs=base["pairs"],eligible_facts=base["facts"],initial_facts=base["initial"])
            for k in keys:
                b=area(base["curves"],k)
                row["control_"+k]=b
                for arm in ("prediction","joint"):
                    armdata=by_arm[arm]
                    row[arm+"_"+k]=area(armdata["curves"],k)-b
                    row[arm+"_local_"+k]=np.mean([armdata["direct"][str(i)][k] for i in (16,32,64,96,128)])
            for arm in ("prediction","joint"):
                np.testing.assert_allclose(row[arm+"_binding"],row[arm+"_gold"]-row[arm+"_swapped"],atol=1e-8)
            rows.append(row)
            group.append(row)
        for k in row:
            if not k.startswith(("prediction_","joint_","control_")):
                continue
            a=np.array([r[k] for r in group])
            m=a.mean()
            w=t.ppf(.975,7)*a.std(ddof=1)/np.sqrt(8)
            summary.append(dict(cut=cut,metric=k,mean=m,lo=m-w,hi=m+w,positive=int((a>0).sum())))
    assert len(rows)==16 and (replay<=np.array([.25,.025])).all()
    save(HERE/"paired.csv",rows)
    save(HERE/"summary.csv",summary)
    labels=dict(prediction_binding="输出误差方向：人物与答案对应分（bit）",prediction_gold="正确配对答案得分变化（bit）",
                prediction_swapped="互换答案得分变化（bit）",prediction_double_correct="两名人物都选对的题对比例变化（百分点）",
                prediction_divergence="首个不同词元的对称偏好变化（bit）",prediction_local_binding="只开关当步 V 位移的对应分差（bit）",
                joint_binding="完整纠错：人物与答案对应分（bit）",control_double_correct="隔断时两人都选对的题对比例（%）")
    lines=["# 第一层 V 的纠错方向是否保住了人物与答案的对应","",
           "同一属性中，两个人物各有一个起点时已学会的答案。将等长且不同的两个答案互换，给全部四种组合作答；分别测模型多偏好各自的正确答案，再在两个人名间取平均。单纯给某一个答案统一加分不能提高这个分数。分数单位为 bit。比例按题对计，种子作为独立统计单位。","",
           "|切口|对比|均值|95% 配对区间|正向种子|","|---:|---|---:|---|---:|"]
    for r in summary:
        if r["metric"] in labels:
            lines.append(f"|{r['cut']}|{labels[r['metric']]}|{r['mean']:.5f}|[{r['lo']:.5f}, {r['hi']:.5f}]|{r['positive']}/8|")
    primary=[r for r in summary if r["metric"]=="prediction_binding"]
    outcome="两批均显示人物条件下的正确答案偏好增强" if all(r["lo"]>0 for r in primary) else "未达到两批均确认的标准"
    lines+=["",f"事前判定为{outcome}。共 48 条训练重放、16 个既有模型，覆盖 {sum(r['eligible_facts'] for r in rows)} 道起点已会且能配对的事实和 {sum(r['pairs'] for r in rows)} 个种子内人物题对。同一模型中的题对会重复使用人物，不能当作独立重复。最大全程回放差 {replay[0]:.5f} 道/百题、{replay[1]:.6f} bit/题。","",
           "除主比较外均为描述性区间。该设计测试同一原问法下区分两人答案的能力；不能确定旧知识在参数中的存储位置，也未测试对改写题的迁移。","",
           "[事前方案](PLAN.md) · [按种子的对照](paired.csv) · [完整区间](summary.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
