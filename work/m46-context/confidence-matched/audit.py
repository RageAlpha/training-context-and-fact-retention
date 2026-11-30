"""Independent audit using decimal baseline values, direct counts, and fact-exposure bins."""
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
import sys

out=Path(__file__).resolve().parent
cohort=sys.argv[1]
assert cohort in ("prior","fresh")
prior=out.parent/"matched-low-lr"
folders=({64:prior/"acquisition/width128",256:prior/"width128"} if cohort=="prior" else
         {w:out/f"acq{w}/width128" for w in (64,256)})
with (out/cohort/"paired-results.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["threshold_centibits"]=="15" and r["step"]=="128"]
with (out/cohort/"eligible-questions.csv").open() as f:
    matched={int(r["seed"]):list(map(int,r["ids"].split())) for r in csv.DictReader(f) if r["threshold_centibits"]=="15"}
retained=Counter()
bins=Counter()
results=[]
for r in rows:
    s=int(r["seed"])
    arms=[json.loads((folders[w]/f"seed{s}-w256.jsonl").read_text(),parse_float=Decimal)["probes"] for w in (64,256)]
    keep=[]
    for i in range(320):
        p,q=[arm["0"] for arm in arms]
        if p["per_fact_ok"][i]==q["per_fact_ok"][i]=="1" and abs(p["per_fact_bits"][i]-q["per_fact_bits"][i])<=Decimal(".15"):
            keep.append(i)
            bins[2**((i//5)%8)]+=1
    assert keep==matched[s] and len(keep)==int(r["n"])
    counts=[sum(arm["128"]["per_fact_ok"][i]=="1" for i in keep) for arm in arms]
    for count,w in zip(counts,(64,256)):
        assert count==int(r[f"correct_{w}_256"])
        retained[w]+=count
    results.append(dict(seed=s,eligible=len(keep),net_answers=counts[0]-counts[1]))
total=sum(bins.values())
report=dict(n_pairs=len(rows),n_eligible=total,exposures=dict(sorted(bins.items())),per_seed=results,
            high_exposure_share=sum(bins[k] for k in (64,128))/total if total else None,
            pooled_correct_short=retained[64],pooled_correct_long=retained[256])
(out/cohort/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
