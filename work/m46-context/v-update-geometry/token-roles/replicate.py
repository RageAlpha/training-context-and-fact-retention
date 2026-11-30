from pathlib import Path
import runpy
import time
import numpy as np
import torch

DIR=Path(__file__).resolve().parent
roles=runpy.run_path(str(DIR/"run_roles.py"))
geo,ex,setup,ps,opt,Intervention=(roles[n] for n in ("geo","ex","setup","ps","opt","Intervention"))
OUT=DIR/"holdout"
OUT.mkdir(exist_ok=True)
OLD=DIR.parent/"constant-heads"
ORIGINAL=ex.splice

def source(w,s):
    return setup.job.load(OLD/f"{s}-{w}-acquire.json")

def path(w,s,d,a):
    return OUT/f"{s}-{w}-{a}.json"

@torch.no_grad()
def exact(model,p,closed,items,masks):
    x,y,z=items
    valid=y>=0
    rows,cols=valid.nonzero(as_tuple=True)
    w=p.shape[1]
    v=p.view(3,w,w)[2]
    saved=v.clone()
    signed=torch.nn.functional.linear(model.blocks[0].n1(model.emb(x)),closed-v)
    def evaluate(mask=None):
        def restore_role(module,args,out):
            return torch.cat((out[...,:2*w],out[...,2*w:]+signed*mask[...,None]),-1)
        hook=model.blocks[0].attn.qkv.register_forward_hook(restore_role) if mask is not None else None
        try:
            logits=model(x)
        finally:
            if hook is not None:hook.remove()
        if isinstance(logits,tuple):logits=logits[0]
        ok=((logits.argmax(-1)==y)|~valid).all(1)
        token_scores=logits[rows,cols].double().log_softmax(-1).gather(1,y[rows,cols,None]).flatten()/np.log(2)
        weighted=token_scores*z[rows].double()
        first=valid.cumsum(1)[rows,cols]==1
        return dict(ok="".join("1" if a else "0" for a in ok.tolist()),bits=weighted.sum().item(),first=weighted[first].sum().item())
    model.eval()
    try:
        res={"native":evaluate()}
        for name,mask in masks.items():
            res[name]=evaluate(mask)
        res["all"]=evaluate(sum(a.int() for a in masks.values()).bool())
        v.copy_(closed)
        replay=evaluate()
        res["check_flips"]=sum(a!=b for a,b in zip(replay["ok"],res["all"]["ok"]))
        res["check_bits"]=abs(replay["bits"]-res["all"]["bits"])
        assert res["check_bits"]<.0001
        return res
    finally:
        v.copy_(saved)
        model.train()

def run(w,s,stamp):
    items=geo["questions"](s)
    masks,subsets=roles["position_groups"](s,items)
    closed_file=OUT/f"{s}-{w}-closed.pt"
    local_file=OUT/f"{s}-{w}-roles.json"
    if not path(w,s,0,"control").exists():
        states=[]
        h=Intervention(w,s,"control",None)
        Intervention.patch.__wrapped__.__globals__["probe"]=roles["make_probe"](masks,subsets)
        def keep(model,optimizer,donor):
            norm=h.patch(model,optimizer,donor)
            if len(h.rows)%8==0:
                states.append(model.blocks[0].attn.qkv.weight.detach().view(3,w,w)[2].cpu().clone())
            return norm
        ex.splice=lambda a:keep
        opt.RULES["muon"]=h.rule
        try:
            ex.run(w,s,0,"control")
        finally:
            opt.RULES["muon"]=geo["RULE"]
        assert len(states)==16
        torch.save(torch.stack(states),closed_file)
        setup.dump(local_file,[r for r in h.rows if "probe" in r])
    assert closed_file.exists() and local_file.exists()
    exact_file=OUT/f"{s}-{w}-exact.json"
    if not path(w,s,0,"momentum").exists():
        states=torch.load(closed_file,map_location="cpu",weights_only=True)
        native=ORIGINAL("momentum")
        probes=[]
        tick=0
        def revert(model,optimizer,donor):
            nonlocal tick
            norm=native(model,optimizer,donor)
            tick+=1
            if tick%8==0:
                param=model.blocks[0].attn.qkv.weight
                probes.append(dict(step=tick,**exact(model,param,states[tick//8-1].to(param.device),items,masks)))
            return norm
        ex.splice=lambda a:revert
        ex.run(w,s,0,"momentum")
        setup.dump(exact_file,probes)
    for arm in ("control","momentum"):
        raw=setup.job.load(path(w,s,0,arm))
        ref=setup.job.load(OLD/f"{s}-{w}-{'none' if arm=='control' else arm}.json")
        assert all(raw[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
        assert raw["probes"]["0"]==ref["probes"]["0"] and raw["started"]>stamp
    assert [r["step"] for r in setup.job.load(exact_file)]==list(range(8,129,8))

def main():
    stamp=max(setup.job.freeze(DIR/n) for n in ("REPLICATION-PLAN.md","replicate.py"))
    while not (DIR/"5112-384-roles.json").exists():
        time.sleep(3)
    ex.trunk=source
    setup.paths=ex.paths=lambda s:(ps.POOL,ps.DIR/f"starts-{s-1100}.npy")
    ex.path=path
    ex.instrument_margins()
    for s in range(6201,6209):
        flags=[np.array(list(source(w,s)["probes"]["0"]["per_fact_ok"]))=="1" for w in setup.WIDTHS]
        ids=np.flatnonzero(flags[0]&flags[1]).tolist()
        geo["CASES"][s]=dict(ids=ids,weights=[1.]*len(ids))
        for w in setup.WIDTHS:
            run(w,s,stamp)
        print(s,"verified",flush=True)

if __name__=="__main__":
    main()
