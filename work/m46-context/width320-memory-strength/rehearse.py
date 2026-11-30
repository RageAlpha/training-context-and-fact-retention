from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
PRIOR=TOP/"prospective-320-first8"
sys.path.insert(0,str(PRIOR))
from trial import args,load,train
from model import GPT
from facts import FactWorld

def assignment(base,s):
    rng=np.random.default_rng([90137,s])
    ids=np.flatnonzero(np.asarray(list(base["per_fact_ok"]))=="1")
    halves=[[],[]]
    for attr in range(5):
        sel=ids[ids%5==attr]
        if len(sel)%2: sel=np.delete(sel,rng.integers(len(sel)))
        ids_by_p=sorted(sel,key=lambda i:base["per_fact_bits"][i])
        for i,j in zip(ids_by_p[::2],ids_by_p[1::2]):
            bit=rng.integers(2)
            halves[bit].append(int(i));halves[1-bit].append(int(j))
    return halves

def build_checkpoint(s,part,ids,ref,world,folder):
    cfg=SimpleNamespace(**ref["config"])
    cfg.l1_coeff_state=[cfg.l1_init]
    checkpoint=folder/f"replica-{part}.pt"
    if checkpoint.exists(): return checkpoint
    state=torch.load(cfg.gckpt,weights_only=False,map_location="cpu")
    model=GPT(cfg).cuda()
    model.load_state_dict(state["model"])
    before=world.evaluate(model,"cuda",384)
    assert before["per_fact_ok"]==ref["probes"]["0"]["per_fact_ok"]
    assert np.max(np.abs(np.asarray(before["per_fact_bits"])-ref["probes"]["0"]["per_fact_bits"]))<=.011
    samples=[]
    for i in ids:
        p,v=world.prompt[i//5][i%5]
        samples.append((world.sep+p+v,len(world.sep)+len(p)))
    n=max(len(tokens)-1 for tokens,_ in samples)
    x=torch.zeros((len(ids),n),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(tokens,start) in enumerate(samples):
        x[i,:len(tokens)-1]=torch.tensor(tokens[:-1])
        y[i,start-1:len(tokens)-1]=torch.tensor(tokens[start:])
    x,y=x.cuda(),y.cuda()
    opt=torch.optim.SGD(model.parameters(),lr=.03)
    for _ in range(12):
        opt.zero_grad()
        logits=model(x)
        if isinstance(logits,tuple): logits=logits[0]
        loss=F.cross_entropy(logits.transpose(1,2).float(),y,reduction="none").sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
    state["model"]={k:v.detach().cpu() for k,v in model.state_dict().items()}
    tmp=checkpoint.with_suffix(".partial")
    torch.save(state,tmp);tmp.replace(checkpoint)
    return checkpoint

def main():
    frozen={rel:h for _,h,rel in (line.split() for line in (TOP/"FREEZE.md").read_text().splitlines())}
    assert hashlib.sha256((OUT/"INTERVENTION.md").read_bytes()).hexdigest()==frozen[OUT.name+"/INTERVENTION.md"]
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(TOP/"residual-positions/engine/data/fineweb_v1024/tokenizer.json"))
    for s in range(1901,1909):
        folder=OUT/str(s);folder.mkdir(exist_ok=True)
        ref=load(PRIOR/f"trunks/{s}.json")
        base=ref["probes"]["0"]
        halves=assignment(base,s)
        (folder/"assignment.json").write_text(json.dumps(halves))
        world=FactWorld(tok,64,[1,2,4,8,16,32,64,128],512,seed=s,win=(.25,.75))
        for part,ids in enumerate(halves):
            ck=build_checkpoint(s,part,ids,ref,world,folder)
            cfg=dict(ref["config"],gckpt=str(ck))
            origin=load(PRIOR/f"runs/m46-prospective-w320-s{s}-k0.json")
            for k in (0,256):
                mode="continuous" if k else "split"
                p=folder/f"replica-{part}-k{k}.json"
                if p.exists():continue
                os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==0)),M46_PREFIX=mode,M46_OMIT="none",
                                  M46_STARTS=str(PRIOR/f"starts/{s}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
                tmp=p.with_suffix(".partial")
                assert not tmp.exists()
                with p.with_suffix(".log").open("w") as log,redirect_stdout(log):
                    train.main(args(cfg,f"strength-{s}-{part}-{k}",tmp))
                raw=load(tmp)
                assert raw["config"]==cfg and raw["fed_sha256"]==origin["fed_sha256"] and raw["phase2_hash"]==origin["phase2_hash"]
                assert (raw["prefix_mode"],raw["midpoint_cut"],raw["route"],raw["omit"])==(mode,k==0,"plain","none")
                tmp.replace(p)
            train._CK.clear()
        print(f"{s} complete",flush=True)
if __name__=="__main__":main()
