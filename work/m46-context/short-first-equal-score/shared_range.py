"""Secondary coverage-driven analysis over the validation-loss improvement reached by all six arms."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev
from math import sqrt
from scipy.stats import t

out=Path(__file__).resolve().parent
rates=(.0005,.001,.002)
def first(curve,delta):
    if delta<=1e-12: return 100.
    for (x0,y0),(x1,y1) in zip(curve,curve[1:]):
        if x0<delta and x1>=delta-1e-10 and x1>x0:
            f=min(1,(delta-x0)/(x1-x0))
            return y0+f*(y1-y0)
    raise ValueError(delta)

rows=[]
for s in range(401,409):
    data={(r,w):json.loads((out/"fresh"/str(r)/f"seed{s}-w{w}.jsonl").read_text())["probes"] for r in rates for w in (64,256)}
    for kind in ("web","audit_web","short_web","balanced"):
        curves={}
        for arm,p in data.items():
            a=p["0"]["per_fact_ok"]
            def loss(v):
                return (v["web"]+v["short_web"])/2 if kind=="balanced" else v[kind]
            curves[arm]=[(loss(p["0"])-loss(p[str(i)]),100*sum(x==y=="1" for x,y in zip(a,p[str(i)]["per_fact_ok"]))/a.count("1")) for i in range(0,129,2)]
        bound=min(max(x for x,y in curve) for curve in curves.values())
        if bound<=1e-10:
            rows.append(dict(seed=s,panel=kind,max_shared_progress=bound,avg_window_gain=None,**{f"gain_{r}":None for r in rates}))
            continue
        effect={}
        for r in rates:
            v=[first(curves[r,256],bound*i/20)-first(curves[r,64],bound*i/20) for i in range(21)]
            effect[r]=(sum(v)-.5*(v[0]+v[-1]))/20
        rows.append(dict(seed=s,panel=kind,max_shared_progress=bound,avg_window_gain=mean(effect.values()),**{f"gain_{k}":v for k,v in effect.items()}))
with (out/"shared-range.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
stats={}
for name in ("web","audit_web","short_web","balanced"):
    subset=[r for r in rows if r["panel"]==name and r["avg_window_gain"] is not None]
    vals=[r["avg_window_gain"] for r in subset]
    if len(vals)<2:
        stats[name]=dict(mean=mean(vals) if vals else None,ci=None,positive=sum(x>0 for x in vals),n=len(vals),bounds=[0,0])
        continue
    m=mean(vals); h=float(t.ppf(.975,len(vals)-1)*stdev(vals)/sqrt(len(vals)))
    bounds=[r["max_shared_progress"] for r in subset]
    stats[name]=dict(mean=m,ci=[m-h,m+h],positive=sum(v>0 for v in vals),n=len(vals),bounds=[min(bounds),max(bounds)])
(out/"shared-range.json").write_text(json.dumps(stats,indent=2)+"\n")
print(stats)
