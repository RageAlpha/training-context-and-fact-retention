"""Decompose retained facts by observed answer history; independently audit the AUC."""
import csv
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean
from analyze import stats

out=Path(__file__).resolve().parent
with (out/"arm-results.csv").open() as f:
    primary={(int(r["seed"]),int(r["acquire"]),int(r["window"])):r for r in csv.DictReader(f)}
rows=[]
lookup={}
for (s,a,w),original in primary.items():
    r=json.loads((out/f"acq{a}"/f"seed{s}-w{w}.jsonl").read_text())
    p=r["probes"]
    learned={i for i,v in enumerate(p["0"]["per_fact_ok"]) if v=="1"}
    steady=learned.copy()
    always=[]; again=[]
    for step in range(0,129,8):
        current={i for i in learned if p[str(step)]["per_fact_ok"][i]=="1"}
        steady=steady & current
        always.append(Fraction(100*len(steady),len(learned)))
        again.append(Fraction(100*(len(current)-len(steady)),len(learned)))
    def exact_area(seq):
        return sum(x+y for x,y in zip(seq,seq[1:]))/32
    per=dict(steady=float(exact_area(always)),again=float(exact_area(again)),steady_final=float(always[-1]),again_final=float(again[-1]))
    assert abs(per["steady"]+per["again"]-float(original["auc"]))<1e-9
    assert abs(per["steady_final"]+per["again_final"]-float(original["p128"]))<1e-9
    lookup[s,a,w]=per
    rows.append(dict(seed=s,acquire=a,window=w,**per))
with (out/"answer-history.csv").open("w",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
summary={k:stats([mean(lookup[s,a,256][k]-lookup[s,a,64][k] for a in (64,256)) for s in range(501,509)]) for k in ("steady","again","steady_final","again_final")}
(out/"answer-history.json").write_text(json.dumps(summary,indent=2))
print("Verified exact areas and endpoints for",len(rows),"arms; long-short decomposition", {k:round(v["mean"],3) for k,v in summary.items()})
