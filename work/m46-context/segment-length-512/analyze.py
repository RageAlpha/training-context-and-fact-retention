"""Compute paired boundary-by-window effects and verify every branch's actual input stream."""
import csv,hashlib,json
from pathlib import Path
from statistics import mean,stdev
from math import sqrt
from scipy.stats import t
import numpy as np

out=Path(__file__).resolve().parent
previous=out.parent/"fixed-exposure-windows/width192"
seeds=range(501,509)
acqs=(64,256)
layouts=("split","continuous")
wins=(128,256)
times=list(range(0,129,8))
train=np.memmap(out/"engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)

def area(seq):
    return sum((x+y)*.5 for x,y in zip(seq,seq[1:]))/(len(seq)-1)

def stats(vals):
    m=mean(vals)
    se=stdev(vals)/sqrt(len(vals))
    n=len(vals)
    half95=float(t.ppf(.975,n-1))*se
    half90=float(t.ppf(.95,n-1))*se
    return dict(n=n,mean=m,ci95=[m-half95,m+half95],ci90=[m-half90,m+half90],positive=sum(v>1e-9 for v in vals),negative=sum(v< -1e-9 for v in vals),values=vals)

def export(name,rows):
    with (out/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

curves=[]
controls=[]
arms={}
for seed in seeds:
    starts=np.load(out/f"starts/{seed}.npy")
    assert starts.shape==(128,8)
    h=hashlib.sha256()
    for batch in starts:
        xy=train[batch[:,None]+np.arange(513)].astype(np.int64)
        assert not (xy==0).any()
        h.update(xy.tobytes())
    stream=h.hexdigest()
    for acq in acqs:
        folder=previous/f"acq{acq}"
        old=json.loads((folder/f"seed{seed}-w128.jsonl").read_text())
        initial=old["probes"]["0"]
        learned=[i for i,flag in enumerate(initial["per_fact_ok"]) if flag=="1"]
        assert len(initial["per_fact_ok"])==320 and learned
        controls.append(dict(seed=seed,acquisition=acq,learned=len(learned),phase2_sha256=stream,
                             trunk_sha256=hashlib.sha256((folder/f"trunk-{seed}.pt").read_bytes()).hexdigest()))
        for layout in layouts:
            for w in wins:
                raw=json.loads((out/f"acq{acq}"/layout/f"seed{seed}-w{w}.jsonl").read_text())
                assert raw["phase2_hash"]==stream and raw["config"]==old["config"]
                assert raw["window"]==w and raw["midpoint_cut"]==(layout=="split")
                assert (raw["training_span"],raw["training_rows"],raw["params"],raw["steps"],raw["tokens"])==(512,8,1500480,512,512*4096)
                p=raw["probes"]
                assert p["0"]==initial and set(p)==set(map(str,times))
                values=[]; bits=[]; counts=[]
                for step in times:
                    sample=p[str(step)]
                    correct=sum(sample["per_fact_ok"][i]=="1" for i in learned)
                    counts.append(correct)
                    values.append(100*correct/len(learned))
                    bits.append(mean(sample["per_fact_bits"][i]-initial["per_fact_bits"][i] for i in learned))
                    curves.append(dict(seed=seed,acquisition=acq,layout=layout,window=w,step=step,learned=len(learned),correct=correct,retention=values[-1],bits_change=bits[-1]))
                weighted=100*(counts[0]+counts[-1]+2*sum(counts[1:-1]))/(32*len(learned))
                assert abs(weighted-area(values))<1e-9
                arms[seed,acq,layout,w]=dict(auc=weighted,final=values[-1],bits_auc=area(bits),bits_final=bits[-1],web=raw["val_loss"])
assert len(set(c["phase2_sha256"] for c in controls))==len(seeds)
assert len(set(c["trunk_sha256"] for c in controls))==16
export("observations.csv",curves)
export("controls.csv",controls)
rows=[]
summary={}
for label,group in (("overall",acqs),("short_start",(64,)),("long_start",(256,))):
    output={}
    for metric in ("auc","final","bits_auc","bits_final","web"):
        vals={(layout,w):[mean(arms[s,a,layout,w][metric] for a in group) for s in seeds] for layout in layouts for w in wins}
        diffs={layout:[b-a for a,b in zip(vals[layout,128],vals[layout,256])] for layout in layouts}
        interaction=[b-a for a,b in zip(diffs["split"],diffs["continuous"])]
        output[metric]={"arms":{f"{layout}_{w}":stats(v) for (layout,w),v in vals.items()},
                        **{layout:stats(d) for layout,d in diffs.items()},"interaction":stats(interaction)}
        if metric=="auc":
            for idx,s in enumerate(seeds):
                rows.append(dict(group=label,seed=s,split_gain=diffs["split"][idx],
                                 continuous_gain=diffs["continuous"][idx],interaction=interaction[idx]))
    summary[label]=output
x=summary["overall"]["auc"]["interaction"]
g=summary["overall"]["auc"]["continuous"]
summary["registered"]=dict(stronger_when_continuous=x["mean"]>0 and x["positive"]>=6 and x["ci95"][0]>0,
                           continuous_within_one=g["ci90"][0]>-1 and g["ci90"][1]<1)
export("paired-effects.csv",rows)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("Full-trajectory paired gains", {k:summary["overall"]["auc"][k] for k in ("split","continuous","interaction")})
print(summary["registered"])
