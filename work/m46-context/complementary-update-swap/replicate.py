from pathlib import Path
import hashlib
import sys
OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"cumulative-first-layer-swap"))
from run_trial import run,SEEDS,train
if __name__=="__main__":
    manifest={a[2]:a[1] for x in (TOP/"FREEZE.md").read_text().splitlines() if len(a:=x.split())==3}
    for n in ("PLAN.md","predictions.jsonl"):
        p=OUT/n
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[str(p.relative_to(TOP))]
    for s in SEEDS:
        run(s,"rest",output=OUT)
        train._CK.clear()
        print(f"reverse swap verified {s}",flush=True)
