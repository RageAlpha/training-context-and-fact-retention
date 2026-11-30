"""Replay the original trainer, adding counterfactual probes at four designated steps."""
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import copy
import hashlib
import inspect
import json
import os
import sys
import time
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"prospective-320-first8"))
from trial import train, args, load

FIRST={"blocks.0.attn.qkv.weight","blocks.0.attn.o.weight"}
SEEDS=[*range(3901,3909),*range(1901,1909)]
def freeze_time():
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        date,digest,name=line.split()
        if name=="first-layer-update-swap/PLAN.md":
            assert hashlib.sha256((TOP/name).read_bytes()).hexdigest()==digest
            return datetime.fromisoformat(date).timestamp()
    raise RuntimeError("Missing plan")

def probe(step,model,fw,dev,learned,web,snap,restore,set_read,one_step):
    common=snap()
    weights=dict(model.named_parameters())
    assert FIRST<=weights.keys() and len(weights)==24
    ix=np.array([v=="1" for v in learned])
    @torch.no_grad()
    def evaluate():
        assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
        model.eval()
        try:
            ok,bits=fw._score(model,dev,range(fw.n_eval))
            _,loss=model(web[:,:-1],web[:,1:])
            raw=bits.reshape(-1)[ix]
            return dict(bits=float(raw.mean()),correct=int(ok.reshape(-1)[ix].sum()),learned=int(ix.sum()),
                        web=float(loss.mean()),per_fact_bits=raw.tolist())
        finally:
            model.train()
    before=evaluate()
    after={}
    for read in (0,1):
        restore(copy.deepcopy(common))
        set_read(read)
        one_step()
        after[read]={n:p.detach().clone() for n,p in weights.items()}
    difference={n:float((after[0][n]-after[1][n]).norm()) for n in weights}
    assert min(difference[n] for n in FIRST)>0 and any(difference[n]>0 for n in weights.keys()-FIRST)
    results={}
    for first,rest in ((0,0),(1,0),(0,1),(1,1)):
        with torch.no_grad():
            for n,p in weights.items():
                p.copy_(after[first if n in FIRST else rest][n])
        results[f"{first}{rest}"]=evaluate()
    restore(copy.deepcopy(common))
    assert all(torch.equal(p,common["model"][n]) for n,p in weights.items())
    return dict(step=step,before=before,conditions=results,delta_difference_l2=difference)

def trainer(trajectory,web,rows,enabled=True):
    # Keep the training engine and both optimizers identical to the historical runs.
    source=inspect.getsource(train.main)
    def insert(old,new):
        nonlocal source
        assert source.count(old)==1
        source=source.replace(old,new)
    insert("    observations = {}",'''    observations = {}
    swap_read = trajectory
    blocked = attention_mask("split",dev)
    def set_read(value):
        nonlocal swap_read
        swap_read=value''')
    insert("            for block in model.blocks:\n                block.attn.experiment_mask = visibility",
           "            for layer, block in enumerate(model.blocks):\n                block.attn.experiment_mask = connected if layer==0 and swap_read else blocked")
    insert("        if one_step(step, a.steps):",'''        if swap_enabled and step-fw.w1 in (0,32,64,96):
            saved_hashes=token_hash.copy(),fed_hash.copy()
            swap_rows.append(swap_probe(step-fw.w1,model,fw,dev,observations[0]["per_fact_ok"],
                                        swap_web,snap,restore,set_read,lambda:one_step(step,a.steps)))
            token_hash,fed_hash=saved_hashes
            set_read(trajectory)
        if one_step(step, a.steps):''')
    ns=dict(vars(train),trajectory=trajectory,swap_rows=rows,swap_web=web,swap_probe=probe,swap_enabled=enabled)
    exec(compile(source,str(OUT/"experiment.py")+":historical_trainer","exec"),ns)
    return ns["main"]

def native_reference(seed,trajectory):
    if seed>=3900:
        return TOP/f"fresh-layer-reading/{seed}/read{trajectory}.json"
    if trajectory:
        return TOP/f"width320-memory-strength/upper-layer-mechanism/{seed}/read1.json"
    return TOP/f"prospective-320-first8/runs/m46-prospective-w320-s{seed}-k0.json"

def run(seed,trajectory):
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=True)
    dest=folder/f"path{trajectory}.json"
    if dest.exists():return
    started=time.time()
    assert started>freeze_time()
    base=TOP/("fresh-layer-reading" if seed>=3900 else "prospective-320-first8")
    pool=base/"reading-corpus" if seed>=3900 else TOP/"residual-positions/engine/data/fineweb_v1024"
    trunk=load(base/f"trunks/{seed}.json")
    reference=load(native_reference(seed,trajectory))
    # A common held-out set for both trajectories, restricted to single-document spans.
    val=np.memmap(pool/"val.bin",np.uint16,"r")[:train.FINEWEB_TEST_SEQ*256+1]
    rng=np.random.default_rng([47326,seed]);spans=[]
    while len(spans)<16:
        i=rng.integers(len(val)-257)
        xy=val[i:i+257]
        if not (xy==0).any():spans.append(xy)
    arr=np.stack(spans).astype(np.int64)
    web=torch.from_numpy(arr).to("cuda")
    train.DATASETS["fineweb_v1024"]=str(pool)
    os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                      M46_STARTS=str(base/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    rows=[]
    tmp=dest.with_suffix(".partial")
    if tmp.exists():raise RuntimeError(f"Incomplete output {tmp}")
    with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
        trainer(trajectory,web,rows)(args(trunk["config"],f"swap-{seed}-path{trajectory}",tmp))
    r=load(tmp)
    assert r["config"]==reference["config"] and len(rows)==4
    for key in ("phase2_hash","fed_sha256","val_loss"):
        assert r[key]==reference[key],key
    assert r["probes"].keys()==reference["probes"].keys()
    max_bits=0
    for t,p in r["probes"].items():
        assert p["per_fact_ok"]==reference["probes"][t]["per_fact_ok"],(seed,t)
        err=np.abs(np.array(p["per_fact_bits"])-reference["probes"][t]["per_fact_bits"]).max()
        max_bits=max(max_bits,float(err))
    assert max_bits<.011
    r.update(swaps=rows,max_probe_bits_difference=max_bits,trajectory=trajectory,started=started,
             web_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    tmp.write_text(json.dumps(r));tmp.replace(dest)
if __name__=="__main__":
    for s in SEEDS:
        for trajectory in (0,1):
            run(s,trajectory)
        train._CK.clear()
        print(f"verified {s}",flush=True)
