"""Independently compare replayed curves, panel identities and first actual crossings."""
import csv
import hashlib
import json
from pathlib import Path
from decimal import Decimal

out=Path(__file__).resolve().parent
base=out.parent
checks=[]
for seed in (201,202):
    for lr in (.0005,.001,.002):
        for window in (64,256):
            ref_dir=(base/"confidence-matched/acq256/width128" if lr==.0005 else base/"lr-window/acq256"/str(lr))
            name=f"seed{seed}-w{window}.jsonl"
            ref=json.loads((ref_dir/name).read_text())
            replay=json.loads((out/"pilot"/str(lr)/name).read_text())
            assert ref["phase2_hash"]==replay["phase2_hash"]
            differences=sum(x!=y for step,probe in ref["probes"].items() for x,y in
                            zip(probe["per_fact_ok"],replay["probes"][step]["per_fact_ok"]))
            checks.append(dict(seed=seed,rate=lr,window=window,same_batch=True,
                               changed_exact_answers=differences,abs_final_loss_diff=abs(ref["val_loss"]-replay["val_loss"])))
val=base/"engine/data/fineweb_v1024/val.bin"
def panel_digest(start):
    with val.open("rb") as f:
        f.seek(2*start)
        b=f.read(2*(16384+1))
    assert len(b)==2*(16384+1)
    return hashlib.sha256(b).hexdigest()
audit=dict(calibration=checks,validation_panel=panel_digest(0),audit_panel=panel_digest(1024*256))
if (out/"matches.csv").exists():
    with (out/"matches.csv").open() as f:
        records=[r for r in csv.DictReader(f) if r["comparison"]=="primary"]
    target=json.loads((out/"targets.json").read_text(),parse_float=Decimal)["primary"]
    for r in records:
        row=json.loads((out/"fresh"/r["rate"]/f"seed{r['seed']}-w{r['window']}.jsonl").read_text(),parse_float=Decimal)
        p=row["probes"]
        threshold=p["0"]["web"]-target
        reached=[i for i in range(2,129,2) if p[str(i)]["web"]<=threshold]
        if not reached:
            assert not r["step"]
            continue
        first=reached[0]
        assert int(r["actual_step"])==first
        init=p["0"]["per_fact_ok"]
        def pct(step):
            return Decimal(100)*sum(x==y=="1" for x,y in zip(init,p[str(step)]["per_fact_ok"]))/init.count("1")
        prev=first-2
        high=p[str(prev)]["web"]
        low=p[str(first)]["web"]
        portion=(high-threshold)/(high-low)
        result=pct(prev)+(pct(first)-pct(prev))*portion
        assert abs(float(result)-float(r["retention"]))<1e-7
    audit["verified_primary_arms"]=len(records)
(out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print("Pilot changed exact answers:",sum(x["changed_exact_answers"] for x in checks),
      "max loss difference:",max(x["abs_final_loss_diff"] for x in checks),
      "verified held-out arms:",audit.get("verified_primary_arms",0))
