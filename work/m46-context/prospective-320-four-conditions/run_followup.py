from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import json
import os
import sys
import time

OUT=Path(__file__).resolve().parent
PRIOR=OUT.parent/"prospective-320-first8"
sys.path.insert(0,str(PRIOR))
from trial import args, load, score, train

def verify_freeze():
    manifest={}
    for line in (OUT.parent/"FREEZE.md").read_text().splitlines():
        _,digest,rel=line.split()
        p=OUT.parent/rel
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        manifest[p]=digest
    assert {OUT/"predictions.jsonl",OUT/"jobs.jsonl",OUT/"PLAN.md",PRIOR/"fit.json"} <= manifest.keys()

def run(job,trunk,baseline,written):
    seed,k,tag=job["seed"],job["k"],job["tag"]
    assert k in (4,256)
    mode,route,bound=("split","near",4) if k==4 else ("continuous","plain",8)
    dest=OUT/"runs"/f"{tag}.json"
    cfg=trunk["config"]
    assert Path(cfg["gckpt"])==PRIOR/f"trunks/{seed}.pt" and Path(cfg["gckpt"]).is_file()
    if not dest.exists():
        start=time.time()
        assert start>written
        os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==4)),M46_PREFIX=mode,M46_OMIT="none",
                          M46_STARTS=str(PRIOR/f"starts/{seed}.npy"),RESIDUAL_ROUTE=route,RESIDUAL_K=str(bound))
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        with dest.with_suffix(".log").open("w") as f, redirect_stdout(f):
            train.main(args(cfg,tag,tmp))
        raw=load(tmp)
        raw.update(started=start,finished=time.time())
        tmp.write_text(json.dumps(raw))
    else:
        tmp=dest
        raw=load(dest)
    assert written<raw["started"]<raw["finished"] and raw["config"]==cfg==baseline["config"]
    assert raw["probes"]["0"]==trunk["probes"]["0"]==baseline["probes"]["0"]
    assert raw["route"]==route and raw["boundary_k"]==bound and raw["prefix_mode"]==mode
    assert (raw["midpoint_cut"],raw["omit"],raw["training_rows"],raw["training_span"],raw["window"])==(k==4,"none",8,512,128)
    assert (raw["fed_sha256"],raw["phase2_hash"])==(baseline["fed_sha256"],baseline["phase2_hash"])
    assert raw["device"]=="cuda" and raw["tag"]==tag
    value=score(raw)[0]
    if tmp!=dest: tmp.replace(dest)
    return dict(tag=tag,seed=seed,width=320,k=k,retention=value,finished=raw["finished"])

def main():
    verify_freeze()
    jobs=[json.loads(x) for x in (OUT/"jobs.jsonl").read_text().splitlines()]
    pred={r["tag"]:r for r in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    (OUT/"runs").mkdir(exist_ok=True)
    rows=[]
    for seed in range(1901,1909):
        trunk=load(PRIOR/f"trunks/{seed}.json")
        baseline=load(PRIOR/f"runs/m46-prospective-w320-s{seed}-k0.json")
        for job in (j for j in jobs if j["seed"]==seed):
            rows.append(run(job,trunk,baseline,pred[job["tag"]]["written"]))
        train._CK.clear()
        tmp=OUT/"results.partial"
        tmp.write_text("".join(json.dumps(r)+"\n" for r in rows))
        tmp.replace(OUT/"results.jsonl")
        print(f"{seed}: both new branches complete",flush=True)
if __name__=="__main__":
    main()
