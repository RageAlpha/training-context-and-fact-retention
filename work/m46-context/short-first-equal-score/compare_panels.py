"""Audit the two acquisition conditions, compute alternative targets and describe time differences."""
import csv
import json
from decimal import Decimal
from math import floor,ceil,sqrt
from pathlib import Path
from statistics import mean,stdev
from scipy.stats import t

out=Path(__file__).resolve().parent
old=out.parent/"equal-web-score"
rates=(.0005,.001,.002)
windows=(64,256)
times=list(range(0,129,2))

def interval(xs):
    n=len(xs)
    m=mean(xs) if xs else None
    h=float(t.ppf(.975,n-1))*stdev(xs)/sqrt(n) if n>1 else None
    return dict(n=n,mean=m,ci=[m-h,m+h] if h is not None else None,positive=sum(x>1e-8 for x in xs),
                negative=sum(x< -1e-8 for x in xs),values=xs)

def writecsv(file,rows):
    with (out/file).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def panel(row,kind):
    if kind=="balanced": return (row["web"]+row["short_web"])/2
    return row[kind]

def cross(curve,kind,drop):
    threshold=panel(curve[0],kind)-drop
    for a,b in zip(curve,curve[1:]):
        if panel(a,kind)>threshold>=panel(b,kind):
            frac=float((panel(a,kind)-threshold)/(panel(a,kind)-panel(b,kind)))
            res={k:float(a[k])+frac*(float(b[k])-float(a[k])) for k in a}
            res["real_step"]=b["step"]
            res["real_retention"]=b["retention"]
            return res
    return None

def at(curve,step):
    lower=floor(step/2)
    upper=ceil(step/2)
    w=step/2-lower
    return (1-w)*curve[lower]["retention"]+w*curve[upper]["retention"]

raw={}
checks=[]
for s in range(401,409):
    for lr in rates:
        for win in windows:
            name=f"seed{s}-w{win}.jsonl"
            r=json.loads((out/"fresh"/str(lr)/name).read_text(),parse_float=Decimal)
            prev=json.loads((old/"fresh"/str(lr)/name).read_text(),parse_float=Decimal)
            assert r["acquisition_window"]==64 and prev.get("acquisition_window",256)==256
            assert r["phase2_hash"]==prev["phase2_hash"]
            assert {k:v for k,v in r["config"].items() if k!="gckpt"}=={k:v for k,v in prev["config"].items() if k!="gckpt"}
            p=r["probes"]
            a=p["0"]["per_fact_ok"]
            learned=a.count("1")
            curve=[]
            for step in times:
                probe=p[str(step)]
                n=sum(i==j=="1" for i,j in zip(a,probe["per_fact_ok"]))
                curve.append(dict(step=step,retention=100*n/learned,web=probe["web"],short_web=probe["short_web"],audit_web=probe["audit_web"]))
            raw[s,lr,win]=curve
            checks.append(dict(seed=s,lr=lr,window=win,post_data_sha=r["phase2_hash"],
                               n_initial=learned,n_initial_prior=prev["probes"]["0"]["per_fact_ok"].count("1")))
writecsv("cross-acquisition-controls.csv",checks)
records=[]
results={}
for kind in ("web","audit_web","short_web","balanced"):
    for drop in (Decimal(".16"),Decimal(".08")):
        arms={}
        for key,curve in raw.items():
            arms[key]=cross(curve,kind,drop)
        paired=[]
        for s in range(401,409):
            for lr in rates:
                a,b=[arms[s,lr,w] for w in windows]
                if not a or not b: continue
                short,long=(raw[s,lr,w] for w in windows)
                same=mean(at(long,j)-at(short,j) for j in (a["step"],b["step"]))
                gain=b["retention"]-a["retention"]
                d=dict(panel=kind,drop=float(drop),seed=s,lr=lr,short_step=a["step"],long_step=b["step"],
                       short_ret=a["retention"],long_ret=b["retention"],gain=gain,
                       step_diff=b["step"]-a["step"],same_step=same,timing=gain-same,
                       first_actual=b["real_retention"]-a["real_retention"],
                       audit_web_diff=b["audit_web"]-a["audit_web"],short_web_diff=b["short_web"]-a["short_web"],
                       full_web_diff=b["web"]-a["web"])
                paired.append(d)
                records.append(d)
        complete=[s for s in range(401,409) if sum(x["seed"]==s for x in paired)==3]
        metrics=("short_step","long_step","short_ret","long_ret","gain","step_diff","same_step","timing","first_actual","audit_web_diff","short_web_diff","full_web_diff")
        total={k:interval([mean(x[k] for x in paired if x["seed"]==s) for s in complete]) for k in metrics}
        byrate={str(lr):{k:interval([x[k] for x in paired if x["lr"]==lr]) for k in metrics} for lr in rates}
        tag=kind+"-"+str(float(drop))
        results[tag]=dict(arms=sum(v is not None for v in arms.values()),complete=complete,overall=total,by_rate=byrate,
                          missing=[str(k) for k,v in arms.items() if v is None])
writecsv("panel-pairs.csv",records)
with (old/"seed-effects.csv").open() as f:
    old_effects={int(r["seed"]):float(r["retention_long_minus_short"]) for r in csv.DictReader(f) if r["comparison"]=="primary"}
a=results["web-0.16"]
results["paired_acquisition_interaction_descriptive"]=interval([v-old_effects[s] for s,v in zip(a["complete"],a["overall"]["gain"]["values"])])
with (out/"matches.csv").open() as f:
    primary=[r for r in csv.DictReader(f) if r["comparison"]=="primary"]
for r in primary:
    s,lr,w=int(r["seed"]),float(r["rate"]),int(r["window"])
    res=cross(raw[s,lr,w],"web",Decimal(".16"))
    if res is None:
        assert not r["step"]
    else:
        assert abs(res["step"]-float(r["step"]))<1e-7 and abs(res["retention"]-float(r["retention"]))<1e-7
        assert res["real_step"]==int(r["actual_step"])
(out/"alternatives.json").write_text(json.dumps(results,indent=2)+"\n")
for key,r in results.items():
    if "overall" in r: print(key,r["arms"],r["overall"]["gain"])
