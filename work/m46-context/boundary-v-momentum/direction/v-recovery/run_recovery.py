"""Measure open, cut, and V-only open updates on matched document streams."""
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import hashlib
import inspect
import os
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"prospective"))
import replicate_v2 as design
from score_natural import measures

engine = design.engine
setup = engine.setup
runner = engine.ex.runner


def trainer_for_all_layers():
    # Keep the audited trainer, including its exact snapshot/restore and step checks.
    # The earlier protocol opened only layer zero. Here all three receive the same mask.
    source = inspect.getsource(runner.trainer)
    before = "connected if i==0 and opened else blocked"
    assert source.count(before)==1
    scope = dict(runner.trainer.__globals__)
    exec(compile(source.replace(before,"connected if opened else blocked"),str(HERE/"run_recovery.py")+":trainer","exec"),scope)
    return scope["trainer"]


@torch.no_grad()
def swap_only_v(model,opt,saved):
    p=model.blocks[0].attn.qkv.weight
    weight=p.view(3,p.shape[1],-1)
    moment=opt.state[p]["m"]
    donor_weight, donor_moment=saved["blocks.0.attn.qkv.weight"]
    donor_weight=donor_weight.view_as(weight)
    assert len(saved)==1 and set(opt.state[p])=={"m"}
    qk=weight[:2].clone()
    qk_m=moment[:2].clone()
    untouched=[(u,u._version) for u in model.parameters() if u is not p]
    untouched.extend((v,v._version) for u,state in opt.state.items() if u is not p for v in state.values() if isinstance(v,torch.Tensor))
    dw=(weight[2]-donor_weight[2]).norm().item()
    dm=(moment[2]-donor_moment[2]).norm().item()
    weight[2].copy_(donor_weight[2])
    moment[2].copy_(donor_moment[2])
    assert torch.equal(weight[2],donor_weight[2]) and torch.equal(moment[2],donor_moment[2])
    assert torch.equal(weight[:2],qk) and torch.equal(moment[:2],qk_m)
    assert all(u._version==version for u,version in untouched) and dw>0 and dm>0
    return [dw,dm]


def run(seed,cut,arm,stamp,builder):
    dest=HERE/"runs"/f"{seed}-{arm}.json"
    if dest.exists():
        record=design.read(dest)
        assert record["started"]>stamp and record["arm"]==arm and record["steps"]==128
        return
    ref=design.read(design.HERE/f"{seed}-320-acquire.json")
    history=design.read(design.HERE/"runs"/f"{seed}-320-b{cut}-d-1.json")
    cfg=ref["config"]
    os.environ.update(M46_WINDOW="128", M46_CUT="1", M46_PREFIX="split", M46_OMIT="none",
                      M46_STARTS=str(design.HERE/f"starts-{seed-1100}.npy"), RESIDUAL_ROUTE="plain", RESIDUAL_K="8")
    setup.job.train.DATASETS["fineweb_v1024"]=str(design.POOL)
    web=torch.from_numpy(runner.heldout(design.POOL,seed)).cuda()
    web_curve, probes, swaps = {}, {}, []
    hashes=engine.expected(seed)
    assert hashes==history["batch_hashes"] and cfg["gckpt"]==history["checkpoint"]
    masks={flag:engine.mask_at(cut,"continuous" if flag else "split","cuda") for flag in (False,True)}
    original=setup.GPT.forward
    calls=0
    def checked(model,*args,**kwargs):
        nonlocal calls
        if model.training and len(args)==2 and args[0].shape==(8,512):
            step=calls//2 if arm=="v" else calls
            is_open=arm=="open" or (arm=="v" and calls%2==0)
            assert step<128 and len(model.blocks)==3
            assert all(torch.equal(layer.attn.experiment_mask,masks[is_open]) for layer in model.blocks)
            x,y=(val.detach().cpu().contiguous().numpy().tobytes() for val in args)
            assert hashlib.sha256(x+y).hexdigest()==hashes[step]
            calls+=1
        return original(model,*args,**kwargs)
    native_eval=setup.FactWorld.evaluate
    def observe(world,model,device,at):
        result=native_eval(world,model,device,at)
        gap=at-world.w1
        if gap in web_curve and gap not in probes:
            assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
            probes[gap]={key:result[key] for key in ("per_fact_ok","per_fact_bits")}
            if gap==128:
                raise engine.Measured
        return result
    started=time.time()
    assert started>stamp
    train=builder({"open":"read","cut":"cut","v":"qkv"}[arm],web,web_curve,{},swaps)
    train.__globals__["splice"]=swap_only_v
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine.intervention,"attention_mask",lambda mode,dev:engine.mask_at(cut,mode,dev)))
        stack.enter_context(patch.object(setup.GPT,"forward",checked))
        stack.enter_context(patch.object(setup.FactWorld,"evaluate",observe))
        log=stack.enter_context(dest.with_suffix(".log").open("w"))
        stack.enter_context(redirect_stdout(log))
        try:
            train(setup.job.args(cfg,dest.stem,dest.with_suffix(".unexpected")))
        except engine.Measured:
            pass
        else:
            raise RuntimeError("did not reach final probe")
    assert calls==(256 if arm=="v" else 128) and len(swaps)==(128 if arm=="v" else 0)
    assert sorted(web_curve)==sorted(probes)==list(range(0,129,8))
    assert all(probes[0][k]==ref["probes"]["0"][k]==history["probes"]["0"][k] for k in probes[0])
    raw=dict(seed=seed,arm=arm,cut=cut,steps=128,started=started,checkpoint=cfg["gckpt"],probes=probes,
             web=web_curve,batch_hashes=hashes,forwards=calls,swaps=swaps)
    if arm=="cut":
        ids=np.flatnonzero(np.array(list(probes[0]["per_fact_ok"]))=="1")
        raw["replay_delta"]=(measures(history,ids,128)*-1 + measures(dict(probes={str(k):v for k,v in probes.items()}),ids,128)).tolist()
        e,f=raw["replay_delta"]
        assert abs(e)<=.25 and abs(f)<=.025
    setup.dump(dest,raw)


def main():
    stamp=max(setup.job.freeze(HERE/n) for n in ("PLAN.md","run_recovery.py","score.py"))
    design.configure()
    build=trainer_for_all_layers()
    for seed in design.SEEDS:
        for arm in ("cut","open","v"):
            run(seed,320 if seed<8500 else 192,arm,stamp,build)
        print(seed,"verified",flush=True)


if __name__=="__main__":
    main()
