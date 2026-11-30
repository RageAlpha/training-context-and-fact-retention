from pathlib import Path
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import inspect
import json
import os
import sys
import time
import torch
import numpy as np

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"first-layer-update-swap"))
from experiment import FIRST, SEEDS, train, args, load

def heldout(pool,seed):
    val=np.memmap(pool/"val.bin",np.uint16,"r")[:train.FINEWEB_TEST_SEQ*256+1]
    rng=np.random.default_rng([47326,seed])
    spans=[]
    while len(spans)<16:
        i=rng.integers(len(val)-257)
        xy=val[i:i+257]
        if not (xy==0).any():spans.append(xy)
    return np.stack(spans).astype(np.int64)

@torch.no_grad()
def web_loss(model,web):
    assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
    model.eval()
    try:
        return model(web[:,:-1],web[:,1:])[1].mean().item()
    finally:
        model.train()

@torch.no_grad()
def old_check(model,fw,dev,initial):
    model.eval()
    try:
        ok,bits=fw._score(model,dev,range(fw.n_eval))
    finally:
        model.train()
    ix=np.array([x=="1" for x in initial])
    return dict(correct=int(ok.reshape(-1)[ix].sum()),per_fact_bits=bits.reshape(-1)[ix].tolist())

@torch.no_grad()
def donor(model,optimizer,names=FIRST):
    chosen={n:p for n,p in model.named_parameters() if n in names}
    assert set(chosen)==set(names) and names and names<=FIRST and optimizer.cfg.opt=="muon"
    assert all(set(optimizer.state[p])=={"m"} for p in chosen.values())
    return {n:(p.detach().clone(),optimizer.state[p]["m"].clone()) for n,p in chosen.items()}

@torch.no_grad()
def splice(model,optimizer,new):
    difference=0.
    for n,p in model.named_parameters():
        if n not in new:continue
        w,m=new[n]
        difference+=(p-w).square().sum().item()
        p.copy_(w)
        optimizer.state[p]["m"].copy_(m)
        assert torch.equal(p,w) and torch.equal(optimizer.state[p]["m"],m)
    assert difference>0
    return difference**.5

def trainer(arm,web,web_curve,first_check,audit):
    selected_names={f"blocks.0.attn.{arm}.weight"} if arm in ("qkv","o") else FIRST
    source=inspect.getsource(train.main)
    def change(old,new):
        nonlocal source
        assert source.count(old)==1
        source=source.replace(old,new)
    change("    observations = {}","    observations = {}\n    opened = arm=='read'\n    blocked = attention_mask('split',dev)")
    change("            for block in model.blocks:\n                block.attn.experiment_mask = visibility",
           "            for i,block in enumerate(model.blocks):\n                block.attn.experiment_mask = connected if i==0 and opened else blocked")
    change("        stats = fw.evaluate(model, dev, fw.w1 + gap_step)","        web_curve[gap_step]=web_loss(model,web)\n        stats = fw.evaluate(model, dev, fw.w1 + gap_step)")
    change("        if one_step(step, a.steps):\n            break",'''        if arm in ("swap","rest","qkv","o"):
            snapshot=snap()
            h1,h2=token_hash.copy(),fed_hash.copy()
            opened=arm!="rest"
            assert not one_step(step,a.steps)
            saved=donor(model,mopt,selected_names)
            candidate_tick=mopt.t
            donor_hashes=token_hash.hexdigest(),fed_hash.hexdigest()
            restore(snapshot)
            token_hash,fed_hash=h1,h2
            opened=arm=="rest"
            assert not one_step(step,a.steps)
            assert candidate_tick==mopt.t==snapshot["mt"]+1
            assert donor_hashes==(token_hash.hexdigest(),fed_hash.hexdigest())
            audit.append(splice(model,mopt,saved))
        else:
            assert not one_step(step,a.steps)
        if step==fw.w1:
            first_check.update(old_check(model,fw,dev,observations[0]["per_fact_ok"]))''')
    scope=dict(vars(train),arm=arm,selected_names=selected_names,web=web,web_curve=web_curve,first_check=first_check,audit=audit,
               web_loss=web_loss,old_check=old_check,donor=donor,splice=splice)
    exec(compile(source,str(OUT/"run_trial.py")+":original_trainer","exec"),scope)
    return scope["main"]

def run(seed,arm,output=OUT):
    assert arm in ("cut","swap","rest","read","qkv","o")
    folder=output/str(seed)
    folder.mkdir(exist_ok=True)
    dest=folder/f"{arm}.json"
    if dest.exists():return
    base=TOP/("fresh-layer-reading" if seed>=3900 else "prospective-320-first8")
    pool=base/"reading-corpus" if seed>=3900 else TOP/"residual-positions/engine/data/fineweb_v1024"
    ref=load(TOP/f"first-layer-update-swap/{seed}/path{int(arm=='read')}.json")
    arr=heldout(pool,seed)
    assert hashlib.sha256(arr.tobytes()).hexdigest()==ref["web_sha256"]
    train.DATASETS["fineweb_v1024"]=str(pool)
    os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                      M46_STARTS=str(base/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    curve,first,trace={},{},[]
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    started=time.time()
    with dest.with_suffix(".log").open("w") as f,redirect_stdout(f):
        trainer(arm,torch.from_numpy(arr).to("cuda"),curve,first,trace)(args(ref["config"],f"cumulative-{seed}-{arm}",tmp))
    r=load(tmp)
    assert r["config"]==ref["config"] and all(r[k]==ref[k] for k in ("phase2_hash","fed_sha256"))
    assert r["probes"]["0"]==ref["probes"]["0"] and sorted(curve)==list(range(0,129,8))
    assert len(trace)==(128 if arm in ("swap","rest","qkv","o") else 0)
    if arm in ("qkv","o"):
        name=f"blocks.0.attn.{arm}.weight"
        np.testing.assert_allclose(trace[0],ref["swaps"][0]["delta_difference_l2"][name],rtol=2e-5,atol=1e-9)
    else:
        one=ref["swaps"][0]["conditions"][{"cut":"00","swap":"10","rest":"01","read":"11"}[arm]]
        assert first["correct"]==one["correct"]
        np.testing.assert_allclose(first["per_fact_bits"],one["per_fact_bits"],atol=1e-5,rtol=0)
    if arm in ("cut","read"):
        assert all(r["probes"][t]["per_fact_ok"]==p["per_fact_ok"] for t,p in ref["probes"].items())
        assert r["val_loss"]==ref["val_loss"]
    r.update(arm=arm,started=started,web_curve=curve,web_sha256=ref["web_sha256"],first_check=first,swap_norms=trace)
    tmp.write_text(json.dumps(r));tmp.replace(dest)
if __name__=="__main__":
    plan=OUT/"PLAN.md"
    stamps=[a for l in (TOP/"FREEZE.md").read_text().splitlines() if (a:=l.split())[-1]==str(plan.relative_to(TOP))]
    assert len(stamps)==1 and hashlib.sha256(plan.read_bytes()).hexdigest()==stamps[0][1]
    for seed in SEEDS:
        for arm in ("cut","swap","read"):run(seed,arm)
        train._CK.clear()
        print(f"{seed} verified",flush=True)
