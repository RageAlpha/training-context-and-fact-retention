import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP.parents[1]/"fit"))
import prereg

def main():
    assert not any((OUT/n).exists() for n in ("predictions.jsonl","trunks","starts","results.jsonl"))
    source=TOP/"width320-memory-strength/upper-layer-mechanism/branches.csv"
    with source.open() as f: rows=[r for r in csv.DictReader(f) if r["frozen"]=="0"]
    codes=(0,1,23,123)
    assert len(rows)==32 and {(int(r["seed"]),int(r["read"])) for r in rows}=={(s,c) for s in range(1901,1909) for c in codes}
    means={c:mean(float(r["retention"]) for r in rows if int(r["read"])==c) for c in codes}
    fit=OUT/"fit.json"
    fit.write_text(json.dumps(dict(spec=dict(kind="linear",y="retention",vars={"R":"read"},terms=["R==1","R==23","R==123"]),params=[means[0],*[means[c]-means[0] for c in codes[1:]]]),indent=2))
    jobs=[dict(tag=f"fresh-read{c}-{s}",seed=s,read=c) for s in range(3901,3909) for c in codes]
    jobfile=OUT/"jobs.jsonl"; jobfile.write_text("".join(json.dumps(j)+"\n" for j in jobs))
    prereg.virtual_row=lambda j,defaults,data: {"read":j["read"]}
    pred=OUT/"predictions.jsonl"
    prereg.cmd_write(SimpleNamespace(fit=str(fit),jobs=str(jobfile),out=str(pred),results=str(OUT/"results.jsonl"),defaults="{}",data=""))
    records=[json.loads(x) for x in pred.read_text().splitlines()]
    assert len(records)==32 and all(r["pred"]==round(means[j["read"]],5) and r["tag"]==j["tag"] for j,r in zip(jobs,records))
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (TOP/"FREEZE.md").open("a") as f:
        for p in (OUT/"PLAN.md",jobfile,fit,pred):
            f.write(f"{now} {hashlib.sha256(p.read_bytes()).hexdigest()} {p.relative_to(TOP)}\n")
            p.chmod(0o444)
    print(means)
if __name__=="__main__":main()
