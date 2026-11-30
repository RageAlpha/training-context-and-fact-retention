import json
from pathlib import Path
from statistics import mean
root = Path(__file__).resolve().parent
rows=[]
for seed in range(101,107):
    arms = {(a,w):json.loads((folder/f"seed{seed}-w{w}.jsonl").read_text())["probes"]
            for a,folder in ((64,root/"width128"),(256,root.parent/"width128")) for w in (64,256)}
    common={i for i in range(320) if all(arms[a,64]["0"]["per_fact_ok"][i]=="1" for a in (64,256))}
    row={"seed":seed}
    for a in (64,256):
        first=arms[a,64]["0"]
        row[f"learned_{a}"]=first["per_fact_ok"].count("1")
        row[f"common_bits_before_{a}"]=mean(first["per_fact_bits"][i] for i in common)
        for w in (64,256):
            row[f"correct_final_{a}_{w}"]=arms[a,w]["128"]["per_fact_ok"].count("1")
    for w in (64,256):
        row[f"short_acq_advantage_pp_{w}"]=100*sum(int(arms[64,w]["128"]["per_fact_ok"][i])-int(arms[256,w]["128"]["per_fact_ok"][i]) for i in common)/len(common)
    rows.append(row)
summary={k:mean(r[k] for r in rows) for k in rows[0] if k!="seed"}
(root/"acquisition-descriptive.json").write_text(json.dumps(dict(averages=summary,per_seed=rows),indent=2)+"\n")
print(summary)
