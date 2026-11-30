from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
PRIOR=TOP/"cumulative-first-layer-swap"
sys.path.insert(0,str(PRIOR))
from analyze_results import scan, average, fieller, TIMES, COHORTS

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def interval(v,level=.95):
    v=np.asarray(v)
    m=v.mean();half=t.ppf((1+level)/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return m,m-half,m+half

def summarize(v,level=.95,digits=2):
    m,l,h=interval(v,level)
    return f"{m:+.{digits}f} [{l:+.{digits}f}, {h:+.{digits}f}]"

def main():
    runs,curves=scan()
    freeze={}
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        date,h,name=line.split()
        if name.startswith(OUT.name+"/"):
            assert hashlib.sha256((TOP/name).read_bytes()).hexdigest()==h
            freeze[name]=datetime.fromisoformat(date).timestamp()
    assert len(freeze)==2
    pred={r["seed"]:r["predicted"] for l in (OUT/"predictions.jsonl").read_text().splitlines() if (r:=json.loads(l))}
    report=["# 反向交换与四组累计比较","",
            "使用相同两批既有模型，新增 16 条反向交换分支，与此前 48 条配对。成绩为每百道起初会答的题中还能答对几道。全程主指标为每隔 8 步测试一次的梯形平均。反向组两种候选更新均在本组当时相同权重和优化器状态上计算。两种读法分别是全层隔断和仅第一层注意力能回看。",""]
    paired=[];positive=[];equivalence=[]
    for group in COHORTS:
        seeds=range(group,group+8)
        for seed in seeds:
            p=OUT/str(seed)/"rest.json"
            r=json.loads(p.read_text()); ref=json.loads((PRIOR/str(seed)/"cut.json").read_text())
            assert r["arm"]=="rest" and r["started"]>max(freeze.values())
            assert all(r[k]==ref[k] for k in ("config","web_sha256","fed_sha256","phase2_hash"))
            assert r["probes"]["0"]==ref["probes"]["0"] and len(r["swap_norms"])==128 and min(r["swap_norms"])>0
            assert sorted(map(int,r["web_curve"]))==list(TIMES)==sorted(map(int,r["probes"]))
            hist=json.loads((TOP/f"first-layer-update-swap/{seed}/path0.json").read_text())
            one=hist["swaps"][0]["conditions"]["01"]
            np.testing.assert_allclose(r["first_check"]["per_fact_bits"],one["per_fact_bits"],atol=1e-5,rtol=0)
            assert r["first_check"]["correct"]==one["correct"]
            ix=[i for i,x in enumerate(ref["probes"]["0"]["per_fact_ok"]) if x=="1"]
            acc=[];web=[]
            for step in TIMES:
                ok=r["probes"][str(step)]["per_fact_ok"]
                assert len(ok)==320 and set(ok)<={"0","1"}
                acc.append(100*sum(ok[i]=="1" for i in ix)/len(ix))
                web.append(r["web_curve"][str(step)])
                curves.append(dict(cohort=group,seed=seed,arm="rest",step=step,accuracy=acc[-1],web=web[-1]))
            assert np.isfinite(web).all() and acc[0]==100
            runs.append(dict(cohort=group,seed=seed,arm="rest",learned=len(ix),auc=average(acc),end=acc[-1],
                             web_auc=average(web),web_end=web[-1],web_final=r["val_loss"]))
        def values(arm,key):
            rows=sorted((r for r in runs if r["cohort"]==group and r["arm"]==arm),key=lambda r:r["seed"])
            assert [r["seed"] for r in rows]==list(seeds)
            return np.array([r[key] for r in rows])
        labels={"cut":"全部取隔断更新","swap":"仅第一层注意力取回看更新","rest":"仅其余 22 个参数张量取回看更新","read":"全部取回看更新"}
        report.extend([f"## {group}–{group+7}","","|更新取法|全程旧题成绩|最终旧题成绩|相对隔断全程增益 [95% 区间]|最终标准网页损失|","|---|---:|---:|---:|---:|"])
        for arm,label in labels.items():
            v=values(arm,"auc")
            report.append(f"|{label}|{v.mean():.2f}|{values(arm,'end').mean():.2f}|{summarize(v-values('cut','auc'))}|{values(arm,'web_final').mean():.5f}|")
        cut,first,rest,joint=[values(a,"auc") for a in labels]
        dg1=first-cut;dg2=rest-cut;both=joint-cut
        interaction=both-dg1-dg2
        predicted=np.array([pred[s] for s in seeds])
        np.testing.assert_allclose(interaction,predicted-rest)
        _,l,h=interval(interaction,.9)
        positive.append(interval(dg2)[1]>0);equivalence.append(l>-1 and h<1)
        report.extend(["",f"其余参数单独更新时，{sum(dg2>0)}/8 个模型优于隔断。末次旧题成绩与隔断之差为 {summarize(values('rest','end')-values('cut','end'))} 道。",
                       f"其余参数单独收益减第一层注意力单独收益为 {summarize(dg2-dg1)} 道。"])
        for label,gain in (("仅第一层注意力",dg1),("仅其余参数",dg2)):
            ci=fieller(gain,both)
            span=f"{ci[0]:.1%} 至 {ci[1]:.1%}" if ci is not None else "区间无界"
            report.append(f"{label}相对联合收益的比例为 {gain.mean()/both.mean():.1%}（95% 配对区间 {span}）。")
        report.extend([f"交互项（联合减两个单独收益之和）为 {summarize(interaction)} 道，90% 配对区间为 [{l:+.2f}, {h:+.2f}]。±1 道等效标准：{'达到' if equivalence[-1] else '未达到'}。",
                       f"加法预测的其余参数收益为 {(predicted-cut).mean():.2f} 道，实测 {dg2.mean():.2f} 道。每模型预测绝对误差均值 {np.mean(abs(predicted-rest)):.2f} 道。",
                       f"反向组减隔断组的最终标准网页损失差为 {summarize(values('rest','web_final')-values('cut','web_final'),digits=5)} nat/词元（越低越好）。",""])
        for j,s in enumerate(seeds):
            paired.append(dict(seed=s,first=dg1[j],rest=dg2[j],joint=both[j],interaction=interaction[j],
                               predicted_rest_score=predicted[j],observed_rest_score=rest[j]))
    report.extend(["## 共同判据","",f"两批均支持其余参数的单独正向收益：{'是' if all(positive) else '否'}。两批均支持误差不超过每百题 ±1 道的可加性：{'是' if all(equivalence) else '否'}。区间单位为种子，分批配对估计。后者未通过时，不能自动断言有超过一题的交互效应。","",
                   "第一层组仅包括该层注意力 qkv、o 两个权重矩阵。其余组包括同层其他参数、其他层及词嵌入等。只改变更新来源，两个候选在梯度裁剪前后均独立计算，并继承所取参数对应的优化器状态。四条轨迹训练材料与起点相同，但随步骤发展出不同权重。结论适用于本模型和题型。"])
    assert len(paired)==16 and len(runs)==64 and len(curves)==1088
    write("paired.csv",paired);write("branches.csv",runs);write("curves.csv",curves)
    (OUT/"RESULTS.md").write_text("\n".join(report)+"\n")
    print("\n".join(report))
if __name__=="__main__":main()
