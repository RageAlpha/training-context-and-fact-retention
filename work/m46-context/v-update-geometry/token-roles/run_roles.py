from pathlib import Path
import runpy
import numpy as np
import torch

DIR = Path(__file__).resolve().parent
geo = runpy.run_path(str(DIR.parent / "run.py"))
ex, setup, ps, opt = (geo[n] for n in ("ex","setup","ps","opt"))
Intervention = geo["Intervention"]
ROLES = ("separator","name","relation","answer_prefix")


def position_groups(seed, items):
    from facts import REL
    tokenizer = geo["Tokenizer"].from_file(str(ps.POOL/"tokenizer.json"))
    fw = setup.FactWorld(tokenizer,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
    x,y,z = items
    groups = torch.full(x.shape,-1,dtype=torch.long)
    ids = geo["CASES"][seed]["ids"]
    for j,i in enumerate(ids):
        person, attr = divmod(i,5)
        p,a = fw.prompt[person][attr]
        name = tokenizer.encode(" "+fw.names[person]).ids
        rel = tokenizer.encode(" "+REL[attr][1]).ids
        assert name+rel == p
        pieces = (fw.sep,name,rel,a[:-1])
        offset=0
        for k,piece in enumerate(pieces):
            end=offset+len(piece)
            assert x[j,offset:end].tolist()==piece
            groups[j,offset:end]=k
            offset=end
        assert y[j,len(fw.sep+p)-1:offset].tolist()==a
    valid=(y>=0).flip([1]).cumsum(1).flip([1])>0
    assert torch.equal(groups>=0,valid.cpu())
    masks={role:groups==k for k,role in enumerate(ROLES)}
    subsets=[]
    for repeat in range(4):
        pair={key:torch.zeros_like(groups,dtype=torch.bool) for key in ("name","relation")}
        for j,i in enumerate(ids):
            rng=np.random.default_rng([33471,seed,i,repeat])
            positions={k:torch.nonzero(masks[k][j]).flatten().numpy() for k in pair}
            count=min(map(len,positions.values()))
            assert count>0
            for k,pos in positions.items():
                pair[k][j,rng.choice(pos,count,replace=False)]=True
        subsets.append({k:m.cuda() for k,m in pair.items()})
    return {k:m.cuda() for k,m in masks.items()},subsets


def make_probe(masks,subsets):
    @torch.no_grad()
    def measure(model,p,delta,items):
        x,y,z=items
        valid=y>=0
        rows,cols=valid.nonzero(as_tuple=True)
        gold=y[rows,cols]
        count=valid.sum(1)
        first=(valid.cumsum(1)[rows,cols]==1)
        last=(valid.cumsum(1)[rows,cols]==count[rows])
        token_weights=z[rows].double()
        w=p.shape[1]
        att=model.blocks[0].attn
        v=p.view(3,w,w)[2]
        saved=v.clone()
        assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
        def forward(change=None):
            def hook(module,args,out):
                return torch.cat((out[...,:2*w],out[...,2*w:]+change),-1)
            handle=att.qkv.register_forward_hook(hook) if change is not None else None
            try:
                logits=model(x)
            finally:
                if handle is not None:
                    handle.remove()
            if isinstance(logits,tuple):logits=logits[0]
            logp=logits[rows,cols].double().log_softmax(-1).gather(1,gold[:,None]).flatten()/np.log(2)
            weighted=logp*token_weights
            return torch.stack((weighted.sum(),weighted[first].sum(),weighted[last].sum()))
        def difference(change):
            d=(forward(change)-forward(-change))/2
            return dict(zip(("whole","first","last"),d.tolist()))
        model.eval()
        try:
            move=delta*(.001*saved.norm()/delta.norm())
            inputs=model.blocks[0].n1(model.emb(x))
            change=torch.nn.functional.linear(inputs,move)
            v.copy_(saved+move)
            pos=forward()
            v.copy_(saved-move)
            neg=forward()
            direct=((pos-neg)/2).tolist()
            v.copy_(saved)
            results={"all":difference(change)}
            masksum=sum(m.long() for m in masks.values())
            assert masksum.max().item()==1
            for role,mask in masks.items():
                results[role]=difference(change*mask[...,None])
            energy={k:(change.square()*masks[k][...,None]).sum((1,2)).sqrt() for k in ("name","relation")}
            target=(energy["name"]*energy["relation"]).sqrt()
            for key,norm in energy.items():
                assert norm.min()>0
                matched=(change*masks[key][...,None])*(target/norm)[:,None,None]
                torch.testing.assert_close(matched.square().sum((1,2)).sqrt(),target,atol=1e-7,rtol=2e-5)
                results[key+"_energy"]=difference(matched)
                tests=[difference(change*pair[key][...,None]) for pair in subsets]
                results[key+"_count"]={k:float(np.mean([a[k] for a in tests])) for k in tests[0]}
            errors=np.abs(np.array(direct)-np.array(list(results["all"].values())))
            assert errors.max()<.00003,errors
            return dict(effects=results,replay_error=float(errors.max()),
                        token_counts={k:(mask.sum(1)*z).sum().item() for k,mask in masks.items()})
        finally:
            v.copy_(saved)
            model.train()
    return measure


def path(w,s,d,a):
    return DIR/f"{s}-{w}.json"


def main():
    stamp=max(setup.job.freeze(DIR/n) for n in ("PLAN.md","run_roles.py"))
    ex.path=path
    ex.instrument_margins()
    for s in geo["CASES"]:
        for w in setup.WIDTHS:
            d=geo["DOSES"][str(w)]
            trace=DIR/f"{s}-{w}-roles.json"
            if not trace.exists():
                assert not path(w,s,d,"control").exists()
                h=Intervention(w,s,"control",None)
                groups,subsets=position_groups(s,h.items)
                Intervention.patch.__wrapped__.__globals__["probe"]=make_probe(groups,subsets)
                ex.splice=lambda a:h.patch
                opt.RULES["muon"]=h.rule
                try:
                    ex.run(w,s,d,"control")
                finally:
                    opt.RULES["muon"]=geo["RULE"]
                setup.dump(trace,[r for r in h.rows if "probe" in r])
            raw=setup.job.load(path(w,s,d,"control"))
            ref=setup.job.load(ps.new_result(w,s,d,"none"))
            assert raw["started"]>stamp and raw["probes"]["0"]==ref["probes"]["0"]
            assert all(raw[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
            assert [r["step"] for r in setup.job.load(trace)]==list(range(16,129,16))
        print(s,"verified",flush=True)

if __name__=="__main__":
    main()
