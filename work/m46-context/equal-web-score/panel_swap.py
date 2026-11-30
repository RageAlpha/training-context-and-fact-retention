"""Descriptive independent-panel first-crossing check, separate from the main analysis."""
import json
from pathlib import Path
from statistics import mean
from scipy.stats import sem,t

out=Path(__file__).resolve().parent
delta=json.loads((out/"targets.json").read_text())["primary"]
seeds={}
for seed in range(401,409):
    grid={}
    for rate in (.0005,.001,.002):
        for w in (64,256):
            r=json.loads((out/"fresh"/str(rate)/f"seed{seed}-w{w}.jsonl").read_text())
            p=r["probes"]
            flags=p["0"]["per_fact_ok"]
            goal=round(p["0"]["audit_web"]-delta,4)
            for j in range(2,129,2):
                a,b=p[str(j-2)],p[str(j)]
                if a["audit_web"]>goal>=b["audit_web"]:
                    f=(a["audit_web"]-goal)/(a["audit_web"]-b["audit_web"])
                    def pct(v):
                        return 100*sum(x==y=="1" for x,y in zip(flags,v["per_fact_ok"]))/flags.count("1")
                    grid[rate,w]=pct(a)+(pct(b)-pct(a))*f
                    break
    seeds[seed]=dict(hits=len(grid))
    if len(grid)==6:
        seeds[seed].update(window=mean(grid[r,256]-grid[r,64] for r in (.0005,.001,.002)),
                          rate=mean(grid[.0005,w]-grid[.002,w] for w in (64,256)))
res={"seeds":seeds}
for k in ("window","rate"):
    vals=[v[k] for v in seeds.values() if k in v]
    if len(vals)>1:
        m=mean(vals)
        h=float(sem(vals)*t.ppf(.975,len(vals)-1))
        res[k]=dict(n=len(vals),mean=m,ci=[m-h,m+h],wins=sum(v>0 for v in vals))
(out/"panel-swap.json").write_text(json.dumps(res,indent=2)+"\n")
print(res)
