"""Paired interventions in the actual weight displacement due to V momentum."""
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v-headroom"))
import setup
import experiment_v2 as ex
import paired_stream as ps
import opt
from tokenizers import Tokenizer

SOURCE = setup.OUT / "third-stream"
ps.DIR, ps.POOL = SOURCE, SOURCE / "reading-corpus"
setup.paths = ex.paths = ps.new_paths
NAME = "blocks.0.attn.qkv.weight"
RULE = opt.RULES["muon"]
CASES = {c["seed"]: c for c in setup.job.load(SOURCE / "weights.json")}
DOSES = setup.job.load(setup.OUT / "selection.json")["doses"]
ARMS = ("control", "natural", "matched", "scrambled")

def path(w, s, d, a):
    return HERE / f"{s}-{w}-{a}.json"

def meta(w, s, a):
    return HERE / f"{s}-{w}-{a}-trace.json"

def questions(seed):
    case = CASES[seed]
    fw = setup.FactWorld(Tokenizer.from_file(str(ps.POOL / "tokenizer.json")),64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
    rows = []
    for i in case["ids"]:
        p, a = fw.prompt[i//5][i%5]
        rows.append((fw.sep+p, a))
    length = max(len(p)+len(a)-1 for p,a in rows)
    x = torch.zeros((len(rows),length),dtype=torch.long)
    y = torch.full_like(x,-100)
    for j,(p,a) in enumerate(rows):
        seq = torch.tensor(p+a)
        x[j,:len(seq)-1] = seq[:-1]
        y[j,len(p)-1:len(seq)-1] = seq[len(p):]
    z = torch.tensor(case["weights"],dtype=torch.float32,device="cuda")
    return x.cuda(),y.cuda(),z/z.sum()

def score(model, items):
    x,y,z = items
    out = model(x)
    logits = out[0] if isinstance(out,tuple) else out
    losses = torch.nn.functional.cross_entropy(logits.float().transpose(1,2),y,reduction="none")
    return -(losses.sum(1) @ z) / math.log(2)

def probe(model,p,delta,items):
    assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
    model.eval()
    v = p.view(3,p.shape[1],p.shape[1])[2]
    saved = v.detach().clone()
    try:
        with torch.enable_grad():
            val = score(model,items)
            g = torch.autograd.grad(val,p)[0].view_as(p.reshape(3,*v.shape))[2].detach()
        unit = delta / delta.norm()
        step = .001 * saved.norm() * unit
        sensitivity = (g.norm()*saved.norm()).item()
        cos = ((g*unit).sum()/g.norm()).item()
        with torch.no_grad():
            v.copy_(saved + step)
            plus = score(model,items).item()
            v.copy_(saved - step)
            minus = score(model,items).item()
        return dict(score=val.item(),plus=plus,minus=minus,half=(plus-minus)/2,
                    slope=.001*sensitivity*cos,sensitivity=sensitivity,cos=cos)
    finally:
        with torch.no_grad():
            v.copy_(saved)
        model.train()

class Intervention:
    def __init__(self,w,s,a,target):
        self.w,self.arm,self.target=w,a,target
        self.items = questions(s) if a=="control" else None
        self.frames,self.rows=[],[]
        self.shadow=None
        rng=np.random.default_rng([32874,w,s])
        self.signs=torch.from_numpy(rng.choice([-1.,1.],(2,w)).astype("float32")).cuda()

    def rule(self,o,g,weight,state,lr,p):
        if o.names[id(p)]!=NAME:
            return RULE(o,g,weight,state,lr,p)
        assert o.cfg.mom==.95 and o.cfg.mwd==0 and weight.shape==(3,self.w,self.w)
        initial=state.get("m")
        if self.shadow is None:
            alt={} if initial is None else {"m":initial.clone()}
        else:
            alt={"m":initial.clone()}
            alt["m"][2].copy_(self.shadow)
        alternative=RULE(o,g,weight,alt,lr,p)
        ordinary=RULE(o,g,weight,state,lr,p)
        self.frames.append((alt["m"][2].clone(),(ordinary[2]-alternative[2]).clone(),
                            weight[2].clone(),alternative[2].clone()))
        assert len(self.frames)<=2
        return ordinary

    @torch.no_grad()
    def patch(self,model,optimizer,donor):
        assert len(self.frames)==2 and list(donor)==[NAME]
        read,cut=self.frames
        self.frames=[]
        self.shadow=read[0]
        delta,prev,alternate=cut[1:]
        p=model.blocks[0].attn.qkv.weight
        v=p.view(3,self.w,self.w)[2]
        step=len(self.rows)+1
        mag=delta.norm().item()
        size=prev.norm().item()
        relative=mag/size
        row=dict(step=step,relative=relative,norm=mag,weight=size)
        if step==1:
            assert mag==0
        if self.arm=="control" and step%16==0:
            row["probe"]=probe(model,p,delta,self.items)
        if self.arm=="natural":
            v.copy_(prev-alternate)
        if self.arm in ("matched","scrambled") and step>1:
            assert relative>0 and self.target[step-1]>0
            if self.arm=="scrambled":
                delta=delta*self.signs[0,:,None]*self.signs[1,None,:]
            change=delta*(self.target[step-1]/relative)
            achieved=change.norm().item()/size
            assert math.isclose(achieved,self.target[step-1],rel_tol=3e-6)
            row["achieved"]=achieved
            v.add_(change)
        self.rows.append(row)
        return relative

def run_seed(s,arm):
    target=None
    if arm in ("matched","scrambled"):
        traces=[setup.job.load(meta(w,s,"control")) for w in setup.WIDTHS]
        target=np.sqrt(np.prod([[r["relative"] for r in t] for t in traces],axis=0))
    for w in setup.WIDTHS:
        d=DOSES[str(w)]
        out=path(w,s,d,arm)
        tracefile=meta(w,s,arm)
        if not out.exists():
            handle=Intervention(w,s,arm,target)
            opt.RULES["muon"]=handle.rule
            ex.splice=lambda a:handle.patch
            try:
                r=ex.run(w,s,d,arm)
            finally:
                opt.RULES["muon"]=RULE
            assert len(handle.rows)==128
            setup.dump(tracefile,handle.rows)
        r=setup.job.load(out)
        ref=setup.job.load(ps.new_result(w,s,d,"none"))
        assert tracefile.is_file() and r["started"]>STAMP
        for k in ("config","probes","fed_sha256","phase2_hash"):
            if k=="probes":
                assert r[k]["0"]==ref[k]["0"]
            else:
                assert r[k]==ref[k]
        if arm=="control":
            assert r["probes"]==ref["probes"] and r["val_loss"]==ref["val_loss"]
    print(s,arm,"verified",flush=True)

def native_check(s):
    for w in setup.WIDTHS:
        d=DOSES[str(w)]
        ex.splice=ORIGINAL
        r=ex.run(w,s,d,"momentum")
        n=setup.job.load(path(w,s,d,"natural"))
        flips=sum(sum(x!=y for x,y in zip(p["per_fact_ok"],n["probes"][k]["per_fact_ok"])) for k,p in r["probes"].items())
        shift=max(np.abs(np.array(v)-n["margins"][k]).max() for k,v in r["margins"].items())
        print("native audit",w,s,flips,shift,r["val_loss"]-n["val_loss"],flush=True)
        assert flips==0 and shift<.001

if __name__=="__main__":
    STAMP=max(setup.job.freeze(p) for p in (HERE/"PLAN.md",HERE/"run.py",SOURCE/"weights.json"))
    ex.path=path
    ORIGINAL=ex.splice
    ex.instrument_margins()
    for seed in setup.TEST:
        for arm in ARMS:
            run_seed(seed,arm)
            if seed==5101 and arm=="natural":
                native_check(seed)

