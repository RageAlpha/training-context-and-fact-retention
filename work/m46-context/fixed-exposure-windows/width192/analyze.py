"""Calculate normalized retention AUC and paired effects with training seed as the unit."""
import argparse
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev
from scipy.stats import t

out=Path(__file__).resolve().parent
times=list(range(0,129,8))
acqs=(64,256)

def auc(vals):
    return (sum(vals)-0.5*(vals[0]+vals[-1]))/16

def stats(xs):
    m=mean(xs)
    h=float(t.ppf(.975,len(xs)-1))*stdev(xs)/sqrt(len(xs))
    return dict(n=len(xs),mean=m,ci=[m-h,m+h],positive=sum(x>1e-8 for x in xs),
                zero=sum(abs(x)<=1e-8 for x in xs),negative=sum(x< -1e-8 for x in xs),per_seed=xs)

def export(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def analyze(prior):
    assert not prior, 'The small-model results reside in the parent directory'
    dest=out/"previous" if prior else out
    dest.mkdir(exist_ok=True)
    windows=(64,256) if prior else (64,128,256)
    seeds=range(401,409) if prior else range(501,509)
    rows=[]
    arms=[]
    checks=[]
    for seed in seeds:
        batch=None
        for a in acqs:
            folder=(out.parent/("short-first-equal-score" if a==64 else "equal-web-score")/"fresh/0.0005" if prior else out/f"acq{a}")
            orig=None
            for w in windows:
                r=json.loads((folder/f"seed{seed}-w{w}.jsonl").read_text())
                assert (r["steps"],r["tokens"],r["params"],r.get("acquisition_window",256),r["window"])==(512,512*4096,1500480,a,w)
                c=r["config"]
                assert c["seed"]==c["fseed"]==seed and c["lr"]*c["glrx"]==.0005
                if batch is None: batch=r["phase2_hash"]
                assert batch==r["phase2_hash"] and len(batch)==64
                if orig is None:
                    orig=r
                assert r["probes"]["0"]==orig["probes"]["0"] and c==orig["config"]
                if not prior: assert set(r["probes"])==set(map(str,times))
                initial=orig["probes"]["0"]
                ids=[i for i,v in enumerate(initial["per_fact_ok"]) if v=="1"]
                assert len(initial["per_fact_ok"])==320 and ids
                vals=[]
                drifts=[]
                for step in times:
                    p=r["probes"][str(step)]
                    n=sum(p["per_fact_ok"][i]=="1" for i in ids)
                    retention=100*n/len(ids)
                    drift=mean(p["per_fact_bits"][i]-initial["per_fact_bits"][i] for i in ids)
                    vals.append(retention)
                    drifts.append(drift)
                    rows.append(dict(seed=seed,acquire=a,window=w,step=step,learned=len(ids),correct=n,retention=retention,bit_drift=drift))
                assert vals[0]==100 and drifts[0]==0
                arms.append(dict(seed=seed,acquire=a,window=w,auc=auc(vals),p32=vals[4],p64=vals[8],p128=vals[-1],
                    bits_auc=auc(drifts),bits_final=drifts[-1],final_web_loss=r["val_loss"]))
            checks.append(dict(seed=seed,acquire=a,initially_correct=len(ids),batch_hash=batch,
                checkpoint=hashlib.sha256(Path(c["gckpt"]).read_bytes()).hexdigest()))
    assert len(set(x["checkpoint"] for x in checks))==len(seeds)*2
    assert len(set(x["batch_hash"] for x in checks))==len(seeds)
    export(dest/"observations.csv",rows)
    export(dest/"arm-results.csv",arms)
    export(dest/"controls.csv",checks)
    summary={}
    diffs=[]
    by_id={(r["seed"],r["acquire"],r["window"]):r for r in arms}
    metrics=("auc","p32","p64","p128","bits_auc","bits_final","final_web_loss")
    for label,group in [("short",[64]),("long",[256]),("combined",[64,256])]:
        g={}
        summary[label]=g
        for m in metrics:
            v={w:[mean(by_id[s,a,w][m] for a in group) for s in seeds] for w in windows}
            g[m]={str(w):stats(y) for w,y in v.items()}
            for low,high in [(64,256)]+([] if prior else [(64,128),(128,256)]):
                delta=[b-a for a,b in zip(v[low],v[high])]
                g[m][f"{high}-{low}"]=stats(delta)
                if m=="auc":
                    diffs.extend(dict(group=label,seed=s,low=low,high=high,delta_auc=d) for s,d in zip(seeds,delta))
            if not prior and m=="auc":
                g["seeds_strictly_ordered"]=[s for i,s in enumerate(seeds) if v[64][i]+1e-8<v[128][i] and v[128][i]+1e-8<v[256][i]]
    m=summary["combined"]["auc"]["256-64"]
    if not prior:
        g=summary["combined"]
        summary["direction_prediction"]=m["mean"]>0 and m["positive"]>=6
        summary["ordered_prediction"]=all(g["auc"][k]["mean"]>0 for k in ("128-64","256-128")) and len(g["seeds_strictly_ordered"])>=6
    short=summary["short"]["auc"]["256-64"]["per_seed"]
    long=summary["long"]["auc"]["256-64"]["per_seed"]
    summary["acquisition_contrast_descriptive"]=stats([a-b for a,b in zip(short,long)])
    export(dest/"paired-auc.csv",diffs)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Long minus short time-averaged retention:",m)
    if not prior:
        print("128 minus 64:",g["auc"]["128-64"],"256 minus 128:",g["auc"]["256-128"])
        print("Strictly ordered seeds:",g["seeds_strictly_ordered"],"Endpoints:",g["p128"]["256-64"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",action="store_true")
    analyze(p.parse_args().previous)
