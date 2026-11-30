"""Analyze the three reading conditions with each training seed as one replicate."""
from pathlib import Path
import csv
import hashlib
import json
from statistics import mean
import sys

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
TOP = ROOT.parent
PRIOR = TOP/"residual-positions"
sys.path.insert(0, str(PRIOR))
from stats import stats, show, write_csv

SEEDS = range(611,619)
ARMS = ("split-none","allnear-4","continuous-none")
TIMES = range(0,129,8)
def read(p):
    return json.loads(p.read_text())
def file_for(size,arm,s):
    if size=="384": parent=ROOT/"runs"
    elif arm=="allnear-4": parent=TOP/"town-facts/early/runs/people"
    else: parent=PRIOR/"confirmation"
    return parent/arm/f"{s}.json"
def average(curve):
    return mean((a+b)/2 for a,b in zip(curve,curve[1:]))
def metrics(probes,ix):
    keep=[];bits=[]
    for step in TIMES:
        p=probes[str(step)]
        keep.append(100*sum(p["per_fact_ok"][i]=="1" for i in ix)/len(ix))
        bits.append(mean(p["per_fact_bits"][i]-probes["0"]["per_fact_bits"][i] for i in ix))
    return dict(auc=average(keep),end=keep[-1],bits=average(bits))
def fieller(early,total):
    # Invert the paired t test of E-r*T=0: retain ratios whose quadratic is <= 0.
    n=len(total)
    e,m=np.mean(early),np.mean(total)
    ve,cov,_,vt=np.cov(early,total,ddof=1).ravel()
    f=t.ppf(.975,n-1)**2/n
    a=m*m-f*vt
    b=-2*(e*m-f*cov)
    c=e*e-f*ve
    if a<=0 or b*b-4*a*c<0: return None
    return tuple(sorted(((-b-np.sqrt(b*b-4*a*c))/(2*a),(-b+np.sqrt(b*b-4*a*c))/(2*a))))
def main():
    corpus=np.memmap(TOP/"segment-length-512/engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
    arms=[];controls=[]
    for s in SEEDS:
        cfgs={}; initial={}; ids={}
        canonical,fed=hashlib.sha256(),hashlib.sha256()
        starts=np.load(PRIOR/f"starts/{s}.npy")
        assert starts.shape==(128,8)
        for batch in starts:
            tokens=corpus[batch[:,None]+np.arange(513)].astype(np.int64)
            assert not (tokens==0).any()
            canonical.update(tokens.tobytes())
            fed.update(tokens[:,:-1].tobytes());fed.update(tokens[:,1:].tobytes())
        for size,folder in (("192",PRIOR),("384",ROOT)):
            trunk=read(folder/f"trunks/{s}.json")
            cfgs[size]=trunk["config"]
            initial[size]=trunk["probes"]["0"]
            flags=initial[size]["per_fact_ok"]
            assert len(flags)==320 and set(flags)<={"0","1"}
            ids[size]={i for i,v in enumerate(flags) if v=="1"}
        ca,cb=cfgs["192"],cfgs["384"]
        assert cb==dict(ca,d_model=384,n_heads=12,dense_hidden=768,gckpt=cb["gckpt"])
        assert ca["seed"]==ca["fseed"]==s and cb["lr"]*cb["glrx"]==.001 and ca["n_layers"]==3
        shared=ids["192"] & ids["384"]
        assert shared
        controls.append(dict(seed=s,small_learned=len(ids["192"]),large_learned=len(ids["384"]),common_learned=len(shared),phase2_hash=canonical.hexdigest(),fed_hash=fed.hexdigest()))
        for size in cfgs:
            for arm in ARMS:
                row=read(file_for(size,arm,s))
                assert set(row["probes"])==set(map(str,TIMES)) and row["probes"]["0"]==initial[size]
                assert row["config"]==cfgs[size]
                assert row["phase2_hash"]==canonical.hexdigest() and row["fed_sha256"]==fed.hexdigest()
                assert (row["window"],row["training_span"],row["training_rows"],row["omit"])==(128,512,8,"none")
                assert row["route"]==("near" if arm=="allnear-4" else "plain")
                assert row["midpoint_cut"]==(arm!="continuous-none")
                if arm=="allnear-4":assert row["boundary_k"]==4
                assert row["params"]=={"192":1500480,"384":5212800}[size]
                for scope,subset in (("自身",ids[size]),("共同",shared)):
                    arms.append(dict(size=size,seed=s,arm=arm,scope=scope,n=len(subset),web=row["val_loss"],
                                     **metrics(row["probes"],sorted(subset))))
    write_csv(ROOT/"controls.csv",controls);write_csv(ROOT/"arm-results.csv",arms)
    def values(size,arm,scope,metric):
        return np.array([r[metric] for r in arms if (r["size"],r["arm"],r["scope"])==(size,arm,scope)])
    lines=["M46/S09　0.001 学习率下，仅恢复分界后头4个预测位置的前文能否保住约一半的效果？","",
           "3层 GPT，8个配对种子。1500480 / 5212800 参数，宽度192 / 384，头数6 / 12，头维度均32；前馈隐藏宽度384 / 768。只测人工人物资料，学习和测试同一组题。旧宽度来自已完成的对照，更宽的模型从头训练。各宽度三种读法均从同一权重与优化器检查点开始。每个读法都训练全部位置，只变更哪些目标的预测可以用跨越分界的前文。每步4096个新文本目标，128步；每8步测一次，梯形法计算阅读期间的平均保留率。",""]
    paired=[];report={}
    for scope in ("自身","共同"):
        lines.append(f"题目分母：{scope}起点已会的旧题。")
        for size in ("192","384"):
            count=values(size,"split-none",scope,"n")
            lines.append(f"宽度{size}，起点题数 {int(min(count))}–{int(max(count))}，平均 {np.mean(count):.1f}。")
            for arm in ARMS:
                means=[np.mean(values(size,arm,scope,metric)) for metric in ("auc","end","bits","web")]
                lines.append(f"{arm}　全程 {means[0]:.3f}%　终点 {means[1]:.3f}%　旧答案比特增量 {means[2]:.3f}　网页损失 {means[3]:.4f}")
            cut,first,full=[values(size,arm,scope,"auc") for arm in ARMS]
            e,tg=first-cut,full-cut
            positive=bool(stats(e)[1]>0 and stats(tg)[1]>0)
            lower,upper=e-.35*tg,e-.65*tg
            roughly=bool(positive and stats(lower,.90)[1]>0 and stats(upper,.90)[2]<0)
            ratio=np.mean(e)/np.mean(tg)
            ci=fieller(e,tg)
            record=dict(early=float(np.mean(e)),total=float(np.mean(tg)),positive=positive,roughly_half=roughly,ratio=float(ratio),ratio_ci95=ci)
            report[size,scope]=record
            lines.extend([f"前4减隔断（百分点，95%区间）　{show(e)}，{sum(e>0)}/8个种子为正",
                          f"连续减隔断（百分点，95%区间）　{show(tg)}，{sum(tg>0)}/8个种子为正",
                          f"连续减只给前4（百分点，95%区间）　{show(tg-e)}",
                          f"相对收益 {ratio:.1%}；95% Fieller区间 "+(f"[{ci[0]:.1%}, {ci[1]:.1%}]" if ci else "无有界区间"),
                          f"E-0.35T 90%区间 {show(lower,.90)}；E-0.65T 90%区间 {show(upper,.90)}；同时支持35%至65%：{roughly}"])
            for seed,ev,tv in zip(SEEDS,e,tg):paired.append(dict(seed=seed,size=size,scope=scope,early=ev,total=tv))
        for a in ("allnear-4","continuous-none"):
            diffs=[values(size,a,scope,"auc")-values(size,"split-none",scope,"auc") for size in ("192","384")]
            lines.append(f"较宽减较窄：{a}相比隔断的收益差　{show(diffs[1]-diffs[0])} 个百分点")
        lines.append("")
    lines.extend(["所有区间以种子为配对单位，单个比较各自计算；比例是两组配对均值之比。共同题目对照固定了起点答对的题目身份，无法完全匹配起点置信度。固定训练预算和学习率，不能识别所有规模或最优超参数下的规律。题库和模型宽度选择均记录于训练前方案。"])
    write_csv(ROOT/"paired.csv",paired)
    (ROOT/"summary.json").write_text(json.dumps({f"{a}-{b}":r for (a,b),r in report.items()},indent=2,ensure_ascii=False))
    (ROOT/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
