from contextlib import redirect_stdout
import inspect
import os
import sys
import time
import numpy as np
import torch

from setup import (OUT, WIDTHS, DOSES, PILOT, TEST, job, runner, FactWorld, paths, base_dir,
                   trunk, common, rehearse, stream, dump, schedules)
from analyze import write_csv
from subgroups import trajectory, area

def instrument_margins():
    # Record the weakest true-token logit margin during the native exact-match evaluation.
    src=inspect.getsource(FactWorld._score)
    import textwrap
    src=textwrap.dedent(src)
    anchor="        for j, (p, ai, _, _) in enumerate(chunk):"
    assert src.count(anchor)==1
    src=src.replace("    B = 128","    self.raw_margins = []\n    B = 128").replace(anchor,'''        best, ids = logits.float().topk(2,dim=-1)
        gold = logits.float().gather(-1,yy.unsqueeze(-1)).squeeze(-1)
        rival = torch.where(ids[:,:,0]==yy,best[:,:,1],best[:,:,0])
        margin=(gold-rival).masked_fill(~m,float("inf")).amin(dim=1)
        margin=torch.where(margin==0,torch.where(hit,1e-12,-1e-12),margin)
        assert torch.equal(margin>0,hit)
        self.raw_margins.extend(margin.tolist())
'''+anchor)
    ns=dict(inspect.unwrap(FactWorld._score).__globals__)
    exec(compile(src,"margin_probe","exec"),ns)
    FactWorld._score=ns["_score"]

def splice(arm):
    @torch.no_grad()
    def patch(model,opt,saved):
        p=model.blocks[0].attn.qkv.weight
        d=p.shape[1];allw=p.view(3,d,d)
        m=opt.state[p]["m"]
        dw,dm=saved["blocks.0.attn.qkv.weight"];dw=dw.view_as(allw)
        assert m.shape==dm.shape==allw.shape
        old_w,old_m=allw[2].clone(),m[2].clone()
        mag=(allw[2]-dw[2]).norm().item()
        assert mag>0
        if arm in ("v","weight"):allw[2].copy_(dw[2])
        if arm in ("v","momentum"):m[2].copy_(dm[2])
        assert torch.equal(allw[2],dw[2] if arm in ("v","weight") else old_w)
        assert torch.equal(m[2],dm[2] if arm in ("v","momentum") else old_m)
        return mag
    return patch

def path(w,s,d,a):return base_dir(w,s)/f"d{d}-{a}.json"

def run(w,s,d,a):
    dest=path(w,s,d,a)
    if dest.exists():return job.load(dest)
    pool,starts=paths(s);ref=trunk(w,s);cfg=dict(ref["config"])
    if d: cfg["gckpt"]=str(base_dir(w,s)/f"r{d}.pt")
    os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                      M46_STARTS=str(starts),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    job.train.DATASETS["fineweb_v1024"]=str(pool)
    web=runner.heldout(pool,s)
    curve,first,trace,margins={},{},[],{}
    original=FactWorld.evaluate
    def capture(self,model,device,steps):
        result=original(self,model,device,steps)
        step=steps-self.w1
        if step in range(0,129,8) and step not in margins:
            flags=np.array(list(result["per_fact_ok"]))=="1"
            np.testing.assert_array_equal(np.array(self.raw_margins)>0,flags)
            margins[step]=list(self.raw_margins)
        return result
    FactWorld.evaluate=capture
    launch=runner.trainer("cut" if a=="none" else "qkv",torch.from_numpy(web).cuda(),curve,first,trace)
    launch.__globals__["splice"]=splice(a)
    tmp=dest.with_suffix(".partial")
    if tmp.exists():tmp.rename(dest.with_suffix(f".interrupted-{time.time_ns()}"))
    started=time.time()
    try:
        with dest.with_suffix(".log").open("w") as f,redirect_stdout(f):
            launch(job.args(cfg,f"v-headroom-{w}-{s}-{d}-{a}",tmp))
    finally:FactWorld.evaluate=original
    raw=job.load(tmp)
    assert raw["config"]==cfg and (raw["fed_sha256"],raw["phase2_hash"])==stream(s)
    assert sorted(margins)==list(range(0,129,8)) and len(trace)==(0 if a=="none" else 128)
    for step,vector in margins.items():
        np.testing.assert_array_equal(np.array(vector)>0,np.array(list(raw["probes"][str(step)]["per_fact_ok"]))=="1")
    if not d:assert raw["probes"]["0"]==ref["probes"]["0"]
    raw.update(started=started,finished=time.time(),arm=a,dose=d,margins=margins,swap_norms=trace)
    tmp.write_text(__import__("json").dumps(raw));tmp.replace(dest)
    job.train._CK.clear()
    return raw

def measures(raw,ix):
    p=raw["probes"]["0"]
    prob=100*np.mean(2.**-np.array(p["per_fact_bits"])[ix])
    return float(prob),area(trajectory(raw,ix))

def pilot():
    grid=[]
    for s in PILOT:
        ix=common(s)
        for w in WIDTHS:
            rehearse(w,s,ix,DOSES)
            for d in DOSES:
                prob,base=measures(run(w,s,d,"none"),ix)
                grid.append(dict(seed=s,width=w,dose=d,prob=prob,base=base))
        print(f"pilot {s} done",flush=True)
    write_csv(OUT/"calibration.csv",grid)
    index={(w,d):np.mean([[r["prob"],r["base"]] for r in grid if (r["width"],r["dose"])==(w,d)],axis=0)
           for w in WIDTHS for d in DOSES}
    choices=[]
    for a in DOSES:
        for b in DOSES:
            if (a==0)==(b==0):continue
            diff=index[320,a]-index[384,b]
            choices.append((float(((diff/np.array([4.,3.]))**2).sum()),a+b,a,b))
    _,_,a,b=min(choices)
    # Numeric comparison: historic same-width V gain vs common fraction of forgotten questions.
    from width_test import rows_path
    prior=[]
    for s in PILOT:
        ix=common(s)
        for w in WIDTHS:
            _,base=measures(job.load(rows_path(w,s,"none")),ix)
            _,score=measures(job.load(rows_path(w,s,"v")),ix)
            prior.append((w,100-base,score-base))
    coef=sum(x*y for _,x,y in prior)/sum(x*x for _,x,_ in prior)
    chosen=dict(doses={"320":a,"384":b},width_gain={str(w):np.mean([y for z,_,y in prior if z==w]) for w in WIDTHS},
                headroom_factor=coef,calibration_means={str(w):list(index[w,d]) for w,d in [(320,a),(384,b)]})
    lock=OUT/"selection.json"
    if lock.exists():assert job.load(lock)==chosen
    else:dump(lock,chosen)
    job.freeze(lock)
    print("Locked",chosen,flush=True)

def validate():
    stamp=job.freeze(OUT/"selection.json")
    doses=job.load(OUT/"selection.json")["doses"]
    for s in TEST:
        ix=common(s)
        for w in WIDTHS:
            d=doses[str(w)]
            rehearse(w,s,ix,[d])
            pairs=list(dict.fromkeys([(0,"none"),(0,"v")]+[(d,a) for a in ("none","weight","momentum","v")]))
            for dose,arm in pairs:
                raw=run(w,s,dose,arm);assert raw["started"]>stamp
        print(f"validation {s} done",flush=True)

if __name__=="__main__":
    for name in ("PLAN.md","setup.py","experiment_v2.py"):job.freeze(OUT/name)
    instrument_margins()
    schedules()
    pilot()
    validate()

