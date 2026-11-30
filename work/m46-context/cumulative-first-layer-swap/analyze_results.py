"""Verify paired inputs and score the two prespecified cohorts separately."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"width384-first4"))
from analyze import fieller,average

ARMS=("cut","swap","read")
LABEL={"cut":"全隔断","swap":"只交换第一层更新","read":"第一层能回看"}
TIMES=range(0,129,8)
COHORTS=(3901,1901)

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)

def ci(v):
    x=np.array(v);m=x.mean()
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return m,m-h,m+h

def fmt(v):
    m,l,h=ci(v)
    return f"{m:+.2f} [{l:+.2f}, {h:+.2f}]"

def scan():
    runs=[];curves=[]
    plan=OUT/"PLAN.md"
    stamp,digest,_=next(l.split() for l in (TOP/"FREEZE.md").read_text().splitlines() if l.split()[-1]==str(plan.relative_to(TOP)))
    assert hashlib.sha256(plan.read_bytes()).hexdigest()==digest
    for first in COHORTS:
        base=TOP/("fresh-layer-reading" if first==3901 else "prospective-320-first8")
        pool=base/"reading-corpus" if first==3901 else TOP/"residual-positions/engine/data/fineweb_v1024"
        corpus=np.memmap(pool/"train.bin",np.uint16,"r")
        for seed in range(first,first+8):
            h1=hashlib.sha256();h2=hashlib.sha256()
            for row in np.load(base/f"starts/{seed}.npy"):
                xy=corpus[row[:,None]+np.arange(513)].astype(np.int64)
                assert xy.shape==(8,513) and not (xy==0).any()
                h1.update(xy.tobytes());h2.update(xy[:,:-1].tobytes());h2.update(xy[:,1:].tobytes())
            trunk=json.loads((base/f"trunks/{seed}.json").read_text())
            initial=trunk["probes"]["0"]
            ix=np.flatnonzero(np.array(list(initial["per_fact_ok"]))=="1")
            for arm in ARMS:
                r=json.loads((OUT/str(seed)/f"{arm}.json").read_text())
                assert r["started"]>datetime.fromisoformat(stamp).timestamp() and r["arm"]==arm
                assert r["config"]==trunk["config"] and r["probes"]["0"]==initial
                assert r["phase2_hash"]==h1.hexdigest() and r["fed_sha256"]==h2.hexdigest()
                hist=json.loads((TOP/f"first-layer-update-swap/{seed}/path{int(arm=='read')}.json").read_text())
                firststep=hist["swaps"][0]["conditions"][{"cut":"00","swap":"10","read":"11"}[arm]]
                np.testing.assert_allclose(r["first_check"]["per_fact_bits"],firststep["per_fact_bits"],atol=1e-5,rtol=0)
                assert r["first_check"]["correct"]==firststep["correct"] and r["web_sha256"]==hist["web_sha256"]
                assert len(r["swap_norms"])==(128 if arm=="swap" else 0) and all(x>0 for x in r["swap_norms"])
                if arm!="swap":
                    assert r["val_loss"]==hist["val_loss"] and all(r["probes"][k]["per_fact_ok"]==hist["probes"][k]["per_fact_ok"] for k in hist["probes"])
                assert sorted(map(int,r["probes"]))==sorted(map(int,r["web_curve"]))==list(TIMES)
                scores=[];web=[]
                for step in TIMES:
                    probe=r["probes"][str(step)]
                    acc=sum(probe["per_fact_ok"][i]=="1" for i in ix)*100/len(ix)
                    loss=r["web_curve"][str(step)]
                    scores.append(acc);web.append(loss)
                    curves.append(dict(cohort=first,seed=seed,arm=arm,step=step,accuracy=acc,web=loss))
                assert scores[0]==100 and np.isfinite(web).all()
                runs.append(dict(cohort=first,seed=seed,arm=arm,learned=len(ix),auc=average(scores),end=scores[-1],
                                 web_auc=average(web),web_end=web[-1],web_final=r["val_loss"]))
    return runs,curves

def main():
    runs,curves=scan();write("branches.csv",runs);write("curves.csv",curves)
    report=["# 连续 128 步交换第一层注意力的权重更新","",
            "16 个既有三层宽度 320 模型，分为两批，每批 8 个。每模型三条新轨迹。主指标是每百道起初会答的题在阅读期间平均仍能答对的数量：共 17 个时刻，以梯形法平均。终点成绩独立报告。",""]
    paired=[];passed=[]
    for first in COHORTS:
        report.extend([f"## 种子 {first}–{first+7}","","|读法|全程旧题平均|第 128 步旧题|全程留出网页损失|最终标准网页验证损失|","|---|---:|---:|---:|---:|"])
        def vals(arm,key):
            return np.array([r[key] for r in runs if r["cohort"]==first and r["arm"]==arm])
        for arm in ARMS:
            report.append("|"+LABEL[arm]+"|"+"|".join(f"{vals(arm,k).mean():.{n}f}" for k,n in (("auc",2),("end",2),("web_auc",5),("web_final",5)))+"|")
        report.extend(["","|条件差|全程增益 [95% 配对区间]|终点增益 [95% 配对区间]|","|---|---:|---:|"])
        for a,b in (("swap","cut"),("read","cut"),("read","swap")):
            report.append(f"|{LABEL[a]} 减 {LABEL[b]}|{fmt(vals(a,'auc')-vals(b,'auc'))}|{fmt(vals(a,'end')-vals(b,'end'))}|")
        gain=vals("swap","auc")-vals("cut","auc");total=vals("read","auc")-vals("cut","auc")
        ratio=gain.mean()/total.mean()
        bounds=fieller(gain,total)
        ratio_ci="无有限区间" if bounds is None else f"{bounds[0]:.1%} 至 {bounds[1]:.1%}"
        report.extend(["",f"交换组重现回看组收益的 {ratio:.1%}（95% 配对 Fieller 区间 {ratio_ci}）。交换减隔断在 {np.sum(gain>0)}/8 个模型上为正。"])
        for a,b in (("swap","cut"),("read","cut")):
            m,l,h=ci(vals(a,"web_final")-vals(b,"web_final"))
            report.append(f"最终标准网页损失，{LABEL[a]}减{LABEL[b]}为 {m:+.5f} [{l:+.5f}, {h:+.5f}] nat/词元；值低表示网页预测表现更好。")
        report.append("")
        passed.append(ci(gain)[1]>0)
        for j,s in enumerate(range(first,first+8)):
            paired.append(dict(seed=s,swap_gain=gain[j],read_gain=total[j],gap=total[j]-gain[j]))
    write("paired.csv",paired)
    report.extend(["## 设计与核查","",f"两批均达到预设的正向累计收益标准：{'是' if all(passed) else '否'}。输入与目标哈希由原始训练材料和位置表独立复算；每条轨迹第 1 步逐道旧题结果与先前的单步交换实验相符。两端对照均重跑，全部 17 次逐题正误及标准网页验证损失与历史相符。交换组每一步都从当下自身权重和优化器状态计算两种候选更新。第一层注意力的两个矩阵以及各自动量沿用回看候选，其余 22 个可训练张量及其优化器状态沿用隔断候选。每一步各候选读同样的词与目标，核验优化器计步相同。仅第一层允许跨界，旧题和网页测试均使用相同的普通评测设置。网页按后续词预测损失衡量。误差区间按模型配对，累计比例会受参数间相互影响。"])
    (OUT/"RESULTS.md").write_text("\n".join(report)+"\n")
    print("\n".join(report))
if __name__=="__main__":main()
