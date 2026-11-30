from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PRE = HERE.parent/"prospective"
sys.path.insert(0,str(PRE))
from score_natural import measures, output_csv, read


def main():
    rows, summaries = [], []
    max_err, max_length, min_cos, max_clip_fraction = 0.,0.,1.,0.
    replay = np.zeros(2)
    for cut,first in ((320,8401),(192,8501)):
        batch = []
        for seed in range(first,first+8):
            base = read(PRE/"runs"/f"{seed}-320-b{cut}-d-1.json")
            joint = read(HERE.parent/"matched-components"/"runs"/f"{seed}-error-error.json")
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
            original = measures(base,ids,128)
            row = dict(seed=seed,cut=cut,questions=len(ids),joint=measures(joint,ids,128)[0]-original[0])
            lengths = np.array([r["applied"] for r in joint["trace"]])
            for source in ("prediction","propagation","joint"):
                if source=="joint" and seed!=first:
                    continue
                raw = read(HERE/"runs"/f"{seed}-{source}.json")
                assert raw["steps"]==128 and raw["cut"]==cut and raw["batch_hashes"]==base["batch_hashes"]
                assert raw["probes"]["0"]==base["probes"]["0"] and len(raw["probes"])==17
                assert raw["checkpoint"]==base["checkpoint"] and len(raw["trace"])==128
                for i,r in enumerate(raw["trace"]):
                    max_err=max(max_err,r["full_error"],r["applied_error"],r["closure"])
                    min_cos=min(min_cos,r["cosine"])
                    max_clip_fraction=max(max_clip_fraction,r["clipping"]/r["original"])
                    if i:
                        max_length=max(max_length,abs(r["applied"]/lengths[i]-1))
                    else:
                        assert r["applied"]==lengths[i]==0
                value=measures(raw,ids,128)
                if source=="joint":
                    replay=np.maximum(replay,abs(value-measures(joint,ids,128)))
                else:
                    row[source]=value[0]-original[0]
                    row[source+"_bits"]=original[1]-value[1]
                    row[source+"_web"]=raw["web"]["128"]-base["web"]["128"]
            row["difference"]=row["prediction"]-row["propagation"]
            rows.append(row)
            batch.append(row)
        for key in ("difference","prediction","propagation","joint","prediction_web","propagation_web"):
            a=np.array([r[key] for r in batch])
            se=a.std(ddof=1)/np.sqrt(len(a))
            w95,w90=se*t.ppf([.975,.95],len(a)-1)
            m=a.mean()
            summaries.append(dict(cut=cut,key=key,mean=m,lower=m-w95,upper=m+w95,
                                  lo90=m-w90,hi90=m+w90,positive=int((a>0).sum())))
    assert max_length<.001 and max_err<.001 and min_cos>.9999 and (replay<=np.array([.25,.025])).all()
    output_csv(HERE/"paired.csv",rows)
    output_csv(HERE/"summary.csv",summaries)
    titles=dict(difference="换输出误差减换反传路径",prediction="只换输出误差，相对隔断",propagation="只换反传路径，相对隔断",joint="完整纠错，相对隔断",prediction_web="只换输出误差，末步网页损失差",propagation_web="只换反传路径，末步网页损失差")
    lines=["# 切口附近的猜词误差交换实验","","两组均使用切口后最初八次猜词，以同一种子的完整纠错位移长度训练 128 步。主比较为每百道起点已会旧题在 17 次测验间的平均正确数差，每个种子只贡献一项配对结果。","",
           "|切口|对比|均值|95% 区间|正向种子|","|---:|---|---:|---|---:|"]
    for r in summaries:
        n=5 if "web" in r["key"] else 3
        lines.append(f"|{r['cut']}|{titles[r['key']]}|{r['mean']:.{n}f}|[{r['lower']:.{n}f}, {r['upper']:.{n}f}]|{r['positive']}/8|")
    primary=[r for r in summaries if r["key"]=="difference"]
    tag="未分清"
    if all(r["lower"]>0 for r in primary): tag="两批均支持输出误差方向更有利"
    elif all(r["upper"]<0 for r in primary): tag="两批均支持反传路径方向更有利"
    elif all(r["lo90"]>-.2 and r["hi90"]<.2 for r in primary): tag="两批均达到预设等效标准"
    lines += ["",f"事前主比较判定为{tag}。其余区间为描述性，两种单独干预不作加法解释。网页损失差以每词损失计，正值表示变差。","",
              f"32 条干预和 2 条完整纠错重建回放均完成。最大长度误差 {max_length:.3g}，最小方向余弦 {min_cos:.8f}，最大重建与写入相对误差 {max_err:.3g}。裁剪分量与完整纠错范数之比的单步最大值 {max_clip_fraction:.3g}。联合回放最大全程偏差为 {replay[0]:.5f} 道/百题、{replay[1]:.6f} bit/题。","",
              "[事前方案](PLAN.md) · [逐种子数据](paired.csv) · [区间明细](summary.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
