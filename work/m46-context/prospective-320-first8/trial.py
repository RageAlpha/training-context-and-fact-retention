"""Run the frozen jobs, using the same two training engines as the historical widths."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import redirect_stdout

import numpy as np

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"width384-first4"))
from run import ACQUIRE, args, train
sys.path.insert(0,str(TOP/"residual-positions"))
from stats import score

def load(path):
    return json.loads(path.read_text())

def schedule():
    corpus=np.memmap(TOP/"residual-positions/engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
    ends=np.flatnonzero(corpus==0)
    excluded=np.zeros(len(ends)+1,dtype=bool)
    for p in sorted((TOP/"residual-positions/starts").glob("*.npy")):
        excluded[np.searchsorted(ends,np.load(p).ravel())]=True
    folder=OUT/"starts"
    folder.mkdir(exist_ok=True)
    for seed in range(1901,1909):
        rng=np.random.default_rng([46128,seed])
        picks=[]
        while len(picks)<1024:
            offsets=rng.integers(0,len(corpus)-512,4096)
            docs=np.searchsorted(ends,offsets)
            good=(~excluded[docs]) & (docs==np.searchsorted(ends,offsets+512)) & (corpus[offsets]!=0) & (corpus[offsets+512]!=0)
            picks.extend(offsets[good])
        a=np.array(picks[:1024],dtype=np.int64).reshape(128,8)
        excluded[np.searchsorted(ends,a.ravel())]=True
        path=folder/f"{seed}.npy"
        if path.exists(): np.testing.assert_array_equal(a,np.load(path))
        else: np.save(path,a)

def verify_freeze():
    checked=set()
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        _,digest,rel=line.split()
        p=TOP/rel
        if p.parent==OUT:
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
            checked.add(p.name)
    assert checked=={"fit.json","PLAN.md","predictions.jsonl","jobs.jsonl"}

def acquire(seed,output=OUT):
    folder=output/"trunks"
    folder.mkdir(exist_ok=True)
    path=folder/f"{seed}.json"
    ref=load(TOP/"width256-320/320/trunks/611.json")
    cfg=dict(ref["config"],seed=seed,fseed=seed,gckpt=str(folder/f"{seed}.pt"))
    if not path.exists():
        tmp=path.with_suffix(".partial")
        with path.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable,"-I",str(ACQUIRE),*args(cfg,f"pre-acq-{seed}",tmp)],
                           env=dict(os.environ,M46_WINDOW="128"),stdout=log,stderr=subprocess.STDOUT,check=True)
        raw=load(tmp)
        assert raw["config"]==cfg and raw["params"]==ref["params"] and Path(cfg["gckpt"]).exists()
        tmp.replace(path)
    return load(path)

def branch(job,trunk,written):
    seed,k,tag=job["seed"],job["k"],job["tag"]
    folder=OUT/"runs"
    folder.mkdir(exist_ok=True)
    path=folder/f"{tag}.json"
    if not path.exists():
        started=time.time()
        assert written<started
        os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                          M46_STARTS=str(OUT/f"starts/{seed}.npy"),RESIDUAL_ROUTE="near" if k else "plain",RESIDUAL_K="8")
        tmp=path.with_suffix(".partial")
        with path.with_suffix(".log").open("w") as log, redirect_stdout(log):
            train.main(args(trunk["config"],tag,tmp))
        raw=load(tmp)
        assert raw["probes"]["0"]==trunk["probes"]["0"] and raw["config"]==trunk["config"]
        assert raw["route"]==("near" if k else "plain") and raw["boundary_k"]==8
        raw.update(started=started,finished=time.time())
        tmp.write_text(json.dumps(raw))
        tmp.replace(path)
    raw=load(path)
    assert written<raw["started"]<raw["finished"]
    return dict(tag=tag,k=k,seed=seed,width=320,retention=score(raw)[0],finished=raw["finished"])

def main():
    verify_freeze()
    jobs=[json.loads(x) for x in (OUT/"jobs.jsonl").read_text().splitlines()]
    pred={p["tag"]:p for p in (json.loads(x) for x in (OUT/"predictions.jsonl").read_text().splitlines())}
    schedule()
    results=[]
    for seed in range(1901,1909):
        trunk=acquire(seed)
        for job in [j for j in jobs if j["seed"]==seed]:
            results.append(branch(job,trunk,pred[job["tag"]]["written"]))
        train._CK.clear()
        temp=OUT/"results.partial"
        temp.write_text("".join(json.dumps(r)+"\n" for r in results))
        temp.replace(OUT/"results.jsonl")
        print(f"paired seed {seed} complete",flush=True)
if __name__=="__main__":
    main()
