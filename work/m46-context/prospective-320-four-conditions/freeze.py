from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import json
import sys
import hashlib

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
PRIOR=TOP/"prospective-320-first8"
sys.path.insert(0,str(TOP.parents[1]/"fit"))
import prereg

def main():
    fit=PRIOR/"fit.json"
    jobs=OUT/"jobs.jsonl"
    pred=OUT/"predictions.jsonl"
    assert not pred.exists() and not (OUT/"runs").exists()
    assert hashlib.sha256(fit.read_bytes()).hexdigest()=="f436627636271a58e122d05e329ef6af036c3373df773295c037fe1b14687b4b"
    entries=[dict(tag=f"m46-prospective-w320-s{s}-k{k}",width=320,seed=s,k=k) for s in range(1901,1909) for k in (4,256)]
    assert all(not (PRIOR/"runs"/(j["tag"]+".json")).exists() for j in entries)
    jobs.write_text("".join(json.dumps(j)+"\n" for j in entries))
    prereg.virtual_row=lambda job,defaults,data: {"width":job["width"],"k":job["k"]}
    prereg.cmd_write(SimpleNamespace(fit=str(fit),jobs=str(jobs),out=str(pred),results=str(OUT/"results.jsonl"),defaults="{}",data=""))
    assert len(pred.read_text().splitlines())==16
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (TOP/"FREEZE.md").open("a") as f:
        for path in (pred,jobs,OUT/"PLAN.md"):
            f.write(f"{now} {hashlib.sha256(path.read_bytes()).hexdigest()} {path.relative_to(TOP)}\n")
            path.chmod(0o444)
    print(pred.read_text().splitlines()[:2])
if __name__=="__main__":
    main()
