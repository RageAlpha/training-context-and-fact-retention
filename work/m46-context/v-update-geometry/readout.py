from pathlib import Path
import math
import runpy
import sys

import numpy as np
import torch

geo=runpy.run_path(str(Path(__file__).with_name("run.py")))
HERE=geo["HERE"]
ex,setup,ps,opt=(geo[n] for n in ("ex","setup","ps","opt"))
Intervention=geo["Intervention"]
DIR=HERE/"readout"
DIR.mkdir(exist_ok=True)

def odds(model,items):
    x,y,z=items
    logits=model(x)
    if isinstance(logits,tuple):
        logits=logits[0]
    logits=logits[y>=0].double()
    gold=y[y>=0].unsqueeze(1)
    correct=logits.gather(1,gold).squeeze(1)
    logits.scatter_(1,gold,-torch.inf)
    return correct-logits.logsumexp(-1)

def logprob(l):
    return torch.nn.functional.logsigmoid(l)/math.log(2)

@torch.no_grad()
def probe(model,p,delta,items):
    x,y,z=items
    answer=y>=0
    token_weight=z[:,None].expand_as(y)[answer]
    # Input positions up to and including each answer's last prediction position.
    position=answer.flip([1]).cumsum(1).flip([1])>0
    mass=(position*z[:,None])[:,:,None]
    def weighted_norm(h):
        return ((h.float().square()*mass).sum()).sqrt()
    def forward(change=None):
        activ=[]
        def hook(module,args,out):
            activ.append(out.detach())
            return out if change is None else out+change
        handler=model.blocks[0].attn.register_forward_hook(hook)
        try:
            l=odds(model,items)
        finally:
            handler.remove()
        assert len(activ)==1
        return l,activ[0]
    model.eval()
    v=p.view(3,p.shape[1],p.shape[1])[2]
    original=v.clone()
    try:
        _,base=forward()
        move=delta*(.001*original.norm()/delta.norm())
        v.copy_(original+move)
        lp,hp=forward()
        v.copy_(original-move)
        lm,hm=forward()
        v.copy_(original)
        h=(hp-hm)/2
        rel=(weighted_norm(h)/weighted_norm(base)).item()
        def effect(a,b):
            return ((logprob(a)-logprob(b))@token_weight.double()).item()/2
        direct=effect(lp,lm)
        rp,_=forward(h);rm,_=forward(-h)
        replay=effect(rp,rm)
        scaled=h*(.001/rel)
        ep,_=forward(scaled);em,_=forward(-scaled)
        equal=effect(ep,em)
        move_odds=(lp-lm)/2
        midpoint=(lp+lm)/2
        slope=torch.sigmoid(-midpoint)/math.log(2)
        active=move_odds.abs()>1e-12
        slope[active]=(logprob(lp[active])-logprob(lm[active]))/(2*move_odds[active])
        assert abs((slope*move_odds @ token_weight.double()).item()-direct)<1e-9
        return dict(direct=direct,replay=replay,matched=equal,relative=rel,
                    odds=move_odds.tolist(),slope=slope.tolist(),token_weight=token_weight.tolist(),
                    token_ids=y[answer].tolist())
    finally:
        v.copy_(original)
        model.train()

def save_path(w,s,d,arm):
    return DIR/f"{s}-{w}.json"

def main():
    stamp=max(setup.job.freeze(p) for p in (HERE/"READOUT-PLAN.md",HERE/"readout.py"))
    Intervention.patch.__wrapped__.__globals__["probe"]=probe
    ex.path=save_path
    ex.instrument_margins()
    for s in geo["CASES"]:
        for w in setup.WIDTHS:
            d=geo["DOSES"][str(w)]
            tracefile=DIR/f"{s}-{w}-trace.json"
            if not save_path(w,s,d,"control").exists():
                handle=Intervention(w,s,"control",None)
                ex.splice=lambda arm:handle.patch
                opt.RULES["muon"]=handle.rule
                try:
                    r=ex.run(w,s,d,"control")
                finally:
                    opt.RULES["muon"]=geo["RULE"]
                setup.dump(tracefile,[r for r in handle.rows if "probe" in r])
            raw=setup.job.load(save_path(w,s,d,"control"))
            base=setup.job.load(ps.new_result(w,s,d,"none"))
            assert raw["started"]>stamp and raw["probes"]["0"]==base["probes"]["0"]
            assert all(raw[k]==base[k] for k in ("fed_sha256","phase2_hash","config"))
            assert len(setup.job.load(tracefile))==8
        print(s,"readout complete",flush=True)

if __name__=="__main__":
    main()
