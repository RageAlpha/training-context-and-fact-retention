from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"width320-memory-strength/upper-layer-mechanism"))
from experiment import mixed,prior
sys.path.insert(0,str(TOP/"prospective-320-first8"))
from trial import acquire,score
from corpus import POOL

HISTORY=("residual-positions","prospective-320-first8","prefix-mechanism/loss-control","segment-length-512")
CODES={0:(),1:(1,),23:(2,3),123:(1,2,3)}

def paths_file(name):
    return [json.loads(line) for line in (OUT/name).read_text().splitlines()]

def make_schedules():
    corpus=np.memmap(POOL/"train.bin",dtype=np.uint16,mode="r")
    ends=np.flatnonzero(corpus==0)
    used=np.zeros(len(ends)+1,dtype=bool)
    (OUT/"starts").mkdir(exist_ok=True)
    refs={}
    for s in range(3901,3909):
        rng=np.random.default_rng([46128,s])
        starts=[]
        while len(starts)<1024:
            off=rng.integers(0,len(corpus)-512,4096)
            docs=np.searchsorted(ends,off)
            ok=(~used[docs]) & (docs==np.searchsorted(ends,off+512)) & (corpus[off]!=0) & (corpus[off+512]!=0)
            starts.extend(off[ok])
        a=np.array(starts[:1024],dtype=np.int64).reshape(128,8)
        used[np.searchsorted(ends,a.ravel())]=True
        p=OUT/f"starts/{s}.npy"
        if p.exists(): np.testing.assert_array_equal(a,np.load(p))
        else: np.save(p,a)
        h,f=hashlib.sha256(),hashlib.sha256()
        for batch in a:
            xy=corpus[batch[:,None]+np.arange(513)].astype(np.int64)
            assert not (xy==0).any()
            h.update(xy.tobytes());f.update(xy[:,:-1].tobytes());f.update(xy[:,1:].tobytes())
        refs[s]=dict(fed_sha256=f.hexdigest(),phase2_hash=h.hexdigest(),window=128,device="cuda",
                     training_span=512,training_rows=8,route="plain",omit="none")
    return refs

def main():
    manifest={rel:h for _,h,rel in (line.split() for line in (TOP/"FREEZE.md").read_text().splitlines())}
    for name in ("PLAN.md","fit.json","jobs.jsonl","predictions.jsonl"):
        p=OUT/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[str(p.relative_to(TOP))]
    pred={r["tag"]:r for r in paths_file("predictions.jsonl")}
    refs=make_schedules()
    prior.train.DATASETS["fineweb_v1024"]=str(POOL)
    rows=[]
    for seed in range(3901,3909):
        marker=OUT/f"starts/{seed}.started"
        if not marker.exists():
            assert not (OUT/f"trunks/{seed}.pt").exists()
            marker.write_text(str(time.time()))
        assert max(x["written"] for x in pred.values())<float(marker.read_text())
        trunk=acquire(seed,output=OUT)
        initial=torch.load(trunk["config"]["gckpt"],weights_only=False,map_location="cpu")["model"]
        for job in (j for j in paths_file("jobs.jsonl") if j["seed"]==seed):
            code,tag=job["read"],job["tag"]
            mixed(seed,CODES[code],trunk,initial,refs[seed],output=OUT,starts=OUT/f"starts/{seed}.npy",tag=tag)
            r=prior.load(OUT/f"{seed}/read{code}.json")
            assert pred[tag]["written"]<r["started"]<r["finished"] and r["tag"]==tag
            rows.append(dict(tag=tag,read=code,seed=seed,retention=score(r)[0],finished=r["finished"]))
        prior.train._CK.clear()
        tmp=OUT/"results.partial"
        tmp.write_text("".join(json.dumps(r)+"\n" for r in rows));tmp.replace(OUT/"results.jsonl")
        print(f"seed {seed}: four audited branches",flush=True)
if __name__=="__main__":main()
