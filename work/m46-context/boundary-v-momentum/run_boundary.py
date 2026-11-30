from contextlib import contextmanager
from pathlib import Path
import runpy

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
geo=runpy.run_path(str(ROOT.parent/"v-update-geometry"/"run.py"))
setup, ps, ex = (geo[n] for n in ("setup","ps","ex"))
OLD=ROOT.parent/"v-update-geometry/constant-heads"
NAME="blocks.0.attn.qkv.weight"
SEEDS=tuple(range(6201,6209))
WIDTHS=(320,384)
NEW=("front8","later8","except8")
NATIVE_SPLICE=ex.splice

def historic(w,s,a):
    return OLD/f"{s}-{w}-{a}.json"

def path(w,s,d,a):
    return ROOT/f"{s}-{w}-{a}.json"

def ids(s):
    ref=[setup.job.load(historic(w,s,"none"))["probes"]["0"]["per_fact_ok"] for w in WIDTHS]
    return np.flatnonzero(np.logical_and.reduce([np.array(list(r))=="1" for r in ref]))

def retention(raw,ix):
    curve=np.array([(np.array(list(raw["probes"][str(step)]["per_fact_ok"]))[ix]=="1").mean()*100
                    for step in range(0,129,8)])
    return float(((curve[:-1]+curve[1:])/2).mean())

def rel_error(actual,expected):
    return ((actual-expected).norm()/expected.norm().clamp_min(1e-15)).item()

class PartialMomentum:
    def __init__(self,arm):
        self.arm=arm
        self.start=320 if arm=="later8" else 256
        self.frames=[]
        self.history=[]
        self.pending=None

    def capture(self,model,loss):
        assert loss.shape==(8,512) and self.pending is None
        mark=model.blocks[0].attn.experiment_mask
        read=bool(mark[256,255].item())
        assert read==(len(self.frames)==0)
        assert all(not b.attn.experiment_mask[256,255].item() for b in model.blocks[1:])
        p=model.blocks[0].attn.qkv.weight
        size=loss.numel()
        part=loss[:,self.start:self.start+8].sum()/size
        def grad(term):
            return torch.autograd.grad(term,p,retain_graph=True)[0].detach().view(3,p.shape[1],p.shape[1])[2]
        selected=grad(part)
        rest=None
        if len(self.history)%32==0:
            rest=grad((loss[:,:self.start].sum()+loss[:,self.start+8:].sum())/size)
        self.pending=(p,selected,rest)

    @contextmanager
    def installed(self):
        forward=setup.GPT.forward
        original_clip=torch.nn.utils.clip_grad_norm_
        def wrapped(model,*args,**kwargs):
            out=forward(model,*args,**kwargs)
            if model.training and torch.is_grad_enabled() and len(args)>=2 and args[0].shape==(8,512) and args[1] is not None:
                self.capture(model,out[1])
            return out
        def clipped(params,max_norm,*args,**kwargs):
            if self.pending is None:
                return original_clip(params,max_norm,*args,**kwargs)
            p,selected,rest=self.pending
            dim=p.shape[1]
            full=p.grad.detach().view(3,dim,dim)[2]
            before=full.clone()
            split_err=0. if rest is None else rel_error(selected+rest,before)
            norm=original_clip(params,max_norm,*args,**kwargs)
            scale=(max_norm/(norm+1e-6)).clamp(max=1)
            clip_err=rel_error(before*scale,full)
            assert max(split_err,clip_err)<.001
            self.frames.append((selected*scale,full.clone(),scale.item(),split_err,clip_err))
            self.pending=None
            return norm
        setup.GPT.forward=wrapped
        torch.nn.utils.clip_grad_norm_=clipped
        try:
            yield
        finally:
            setup.GPT.forward=forward
            torch.nn.utils.clip_grad_norm_=original_clip

    @torch.no_grad()
    def patch(self,model,opt,saved):
        assert len(self.frames)==2 and self.pending is None and opt.cfg.mom==.95 and opt.cfg.opt=="muon"
        assert list(saved)==[NAME]
        opened,closed=self.frames
        self.frames=[]
        p=model.blocks[0].attn.qkv.weight
        m=opt.state[p]["m"][2]
        total=saved[NAME][1][2]-m
        rate=1-opt.cfg.mom
        full_err=rel_error(rate*(opened[1]-closed[1]),total)
        assert full_err<.001
        near=rate*(opened[0]-closed[0])
        chosen=total-near if self.arm=="except8" else near
        m.add_(chosen)
        self.history.append(dict(step=len(self.history)+1,chosen_norm=chosen.norm().item(),full_norm=total.norm().item(),
                 read_clip=opened[2],cut_clip=closed[2],split_err=max(opened[3],closed[3]),
                 clip_err=max(opened[4],closed[4]),full_err=full_err))
        return self.history[-1]["chosen_norm"]

def run(w,s,arm,stamp):
    rawpath=path(w,s,0,arm)
    hist=ROOT/f"{s}-{w}-{arm}-trace.json"
    if not rawpath.exists():
        if arm in NEW:
            part=PartialMomentum(arm)
            ex.splice=lambda a:part.patch
            with part.installed():
                ex.run(w,s,0,arm)
            assert len(part.history)==128
            setup.dump(hist,part.history)
        else:
            ex.splice=NATIVE_SPLICE
            ex.run(w,s,0,arm)
    raw=setup.job.load(rawpath)
    ref=setup.job.load(historic(w,s,"none"))
    assert all(raw[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
    assert raw["probes"]["0"]==ref["probes"]["0"] and raw["started"]>stamp
    assert len(raw["swap_norms"])==(0 if arm=="none" else 128)
    if arm in NEW:
        assert len(setup.job.load(hist))==128
    return raw

def main():
    stamp=max(setup.job.freeze(ROOT/n) for n in ("PLAN.md","run_boundary.py"))
    ex.trunk=lambda w,s:setup.job.load(historic(w,s,"acquire"))
    setup.paths=ex.paths=lambda s:(ps.POOL,ps.DIR/f"starts-{s-1100}.npy")
    ex.path=path
    ex.instrument_margins()
    s=SEEDS[0]
    diffs=[]
    for w in WIDTHS:
        for a in ("none","momentum"):
            new=run(w,s,a,stamp)
            old=setup.job.load(historic(w,s,a))
            diffs.append(dict(width=w,arm=a,error=retention(new,ids(s))-retention(old,ids(s))))
    rerun=any(abs(d["error"])>.25 for d in diffs)
    setup.dump(ROOT/"replay.json",dict(replay_all=rerun,checks=diffs))
    for s in SEEDS:
        for w in WIDTHS:
            for a in (("none","momentum")+NEW if rerun else NEW):
                run(w,s,a,stamp)
        print(s,"verified",flush=True)

if __name__=="__main__":
    main()
