from pathlib import Path
import runpy

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
base = runpy.run_path(str(DIR.parent / "run_boundary.py"))
setup, ps, ex = (base[k] for k in ("setup", "ps", "ex"))
WIDTHS, SEEDS = base["WIDTHS"], base["SEEDS"]
ARMS = ("first4", "next4", "equal_next4")

def path(w,s,d,a):
    return DIR / f"{s}-{w}-{a}.json"

def trace_path(w,s,a):
    return DIR / f"{s}-{w}-{a}-trace.json"

class Window(base["PartialMomentum"]):
    def __init__(self,arm,target):
        super().__init__(arm)
        self.target=target
        self.start=256 if arm=="first4" else 260
        self.initial=None

    def capture(self,model,loss):
        assert loss.shape==(8,512) and self.pending is None
        read=bool(model.blocks[0].attn.experiment_mask[256,255].item())
        assert read==(len(self.frames)==0)
        assert all(not b.attn.experiment_mask[256,255].item() for b in model.blocks[1:])
        p=model.blocks[0].attn.qkv.weight
        begin,end=self.start,self.start+4
        def grad(total):
            value=torch.autograd.grad(total/loss.numel(),p,retain_graph=True)[0].detach()
            return value.view(3,p.shape[1],p.shape[1])[2]
        selected=grad(loss[:,begin:end].sum())
        rest=None
        if len(self.history)%32==0:
            rest=grad(loss[:,:begin].sum()+loss[:,end:].sum())
        self.pending=p,selected,rest

    @torch.no_grad()
    def patch(self,model,opt,saved):
        step=len(self.history)
        v_m=opt.state[model.blocks[0].attn.qkv.weight]["m"][2]
        signal=(1-opt.cfg.mom)*(self.frames[0][0]-self.frames[1][0])
        if step==0:
            self.initial=signal.cpu().clone()
        old=v_m.clone() if self.target is not None else None
        norm=super().patch(model,opt,saved)
        assert norm>0
        if self.target is not None:
            target=self.target[step]
            assert target>0
            factor=target/norm
            v_m.copy_(old+signal*factor)
            actual=(v_m-old).norm().item()
            assert abs(actual/target-1)<1e-4
        else:
            factor,actual=1.,norm
        self.history[-1].update(scale=factor,applied=actual)
        return actual

def run(w,s,arm,stamp):
    if not path(w,s,0,arm).exists():
        target=None
        if arm=="equal_next4":
            target=[r["applied"] for r in setup.job.load(trace_path(w,s,"first4"))]
        part=base["PartialMomentum"](arm) if arm=="front8" else Window(arm,target)
        ex.splice=lambda a:part.patch
        with part.installed():
            ex.run(w,s,0,arm)
        assert len(part.history)==128
        setup.dump(trace_path(w,s,arm),part.history)
        if arm in ("first4","next4"):
            torch.save(part.initial,DIR/f"{s}-{w}-{arm}-initial.pt")
    raw=setup.job.load(path(w,s,0,arm))
    ref=setup.job.load(base["historic"](w,s,"none"))
    assert all(raw[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
    assert raw["probes"]["0"]==ref["probes"]["0"] and raw["started"]>stamp
    assert len(raw["swap_norms"])==len(setup.job.load(trace_path(w,s,arm)))==128
    return raw

def main():
    stamp=max(setup.job.freeze(DIR/n) for n in ("PLAN.md","run_halves.py"))
    ex.trunk=lambda w,s:setup.job.load(base["historic"](w,s,"acquire"))
    setup.paths=ex.paths=lambda s:(ps.POOL,ps.DIR/f"starts-{s-1100}.npy")
    ex.path=path
    ex.instrument_margins()
    s=SEEDS[0]
    checks=[]
    for w in WIDTHS:
        new=run(w,s,"front8",stamp)
        old=setup.job.load(DIR.parent/f"{s}-{w}-front8.json")
        ix=base["ids"](s)
        checks.append(base["retention"](new,ix)-base["retention"](old,ix))
    rerun=any(abs(x)>.25 for x in checks)
    setup.dump(DIR/"replay.json",dict(rerun=rerun,errors=checks))
    for s in SEEDS:
        for w in WIDTHS:
            for a in (("front8",)+ARMS if rerun else ARMS):
                run(w,s,a,stamp)
            first,second=(torch.load(DIR/f"{s}-{w}-{a}-initial.pt",weights_only=True) for a in ARMS[:2])
            full=setup.job.load(DIR.parent/f"{s}-{w}-front8-trace.json")[0]["chosen_norm"]
            assert abs((first+second).norm().item()/full-1)<.001
        print(s,"verified",flush=True)

if __name__=="__main__":
    main()
