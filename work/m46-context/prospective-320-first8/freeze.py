from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
TOP = OUT.parent
sys.path.insert(0,str(TOP/"width256-320/score1"))
from score import inputs, old
import prereg
from laws import Law

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    pred = OUT/"predictions.jsonl"
    jobs_path = OUT/"jobs.jsonl"
    fit_path = OUT/"fit.json"
    assert not pred.exists() and not (OUT/"trunks").exists() and not (OUT/"runs").exists()
    rows = inputs()+[r for r in old.extract() if r["task"]=="people" and r["width"]==192 and r["k"] in (1,8,32,128)]
    assert len(rows)==128
    _,h,center,c = old.fit(rows,"saturation")
    assert center==(192,0.,True,False)
    w="log2(W/192)"
    s=f"(K/(K+{h}))"
    spec=dict(kind="linear",y="retention",vars={"W":"width","K":"k"},terms=[w,s,f"{s}*{w}"])
    law=Law.from_json(dict(spec=spec,params=[c[i] for i in (0,1,3,4)]))
    np.testing.assert_allclose(law.predict(rows),old.predict(old.fit(rows,"saturation"),rows))
    fit_path.write_text(json.dumps(law.to_json(),indent=2))
    jobs=[dict(tag=f"m46-prospective-w320-s{seed}-k{k}",seed=seed,width=320,k=k)
          for seed in range(1901,1909) for k in (0,8)]
    jobs_path.write_text("".join(json.dumps(j)+"\n" for j in jobs))
    # The intervention is a wrapper parameter and has no equivalent testbed CLI flag.
    # Project the two real job inputs; use the repository writer and scoring format.
    prereg.virtual_row=lambda job,defaults,data: {"width":job["width"],"k":job["k"]}
    prereg.cmd_write(SimpleNamespace(fit=str(fit_path),jobs=str(jobs_path),out=str(pred),
                                    results=str(OUT/"results.jsonl"),defaults="{}",data=""))
    assert len(pred.read_text().splitlines())==16
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (TOP/"FREEZE.md").open("a") as f:
        for path in (pred,fit_path,jobs_path,OUT/"PLAN.md"):
            f.write(f"{now} {digest(path)} {path.relative_to(TOP)}\n")
    for p in (pred,fit_path,jobs_path,OUT/"PLAN.md"):
        p.chmod(0o444)
    print(pred.read_text().splitlines()[:2],digest(pred))

if __name__=="__main__":
    freeze()
