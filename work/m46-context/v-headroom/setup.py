from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
sys.path.insert(0,str(TOP/"qkv-factorial"))
from width_test import job, runner, rows_path
from trial import ACQUIRE
from model import GPT
from facts import FactWorld
from torch.nn import functional as F

PILOT=range(611,615)
TEST=range(5101,5113)
WIDTHS=(320,384)
DOSES=(0,1,2,4,8)
OLD=TOP/"residual-positions"
FRESH=TOP/"fresh-layer-reading/reading-corpus"
torch.set_num_threads(2)

def dump(path,value):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(value,indent=1))
    tmp.replace(path)

def base_dir(w,s):
    folder=OUT/f"w{w}-s{s}"
    folder.mkdir(exist_ok=True)
    return folder

def paths(s):
    if s in PILOT:return OLD/"engine/data/fineweb_v1024",OLD/f"starts/{s}.npy"
    return FRESH,OUT/"starts"/f"{s}.npy"

def schedules():
    folder=OUT/"starts";folder.mkdir(exist_ok=True)
    data=np.memmap(FRESH/"train.bin",np.uint16,"r")
    boundaries=np.append(np.flatnonzero(data==0),len(data))
    docs=np.flatnonzero(np.diff(boundaries)>513)
    rng=np.random.default_rng(515089)
    buckets=np.array_split(rng.permutation(docs),len(TEST))
    for s,group in zip(TEST,buckets):
        chosen=rng.choice(group,1024,replace=True)
        starts=rng.integers(boundaries[chosen]+1,boundaries[chosen+1]-512).reshape(128,8)
        dest=folder/f"{s}.npy"
        if dest.exists():np.testing.assert_array_equal(np.load(dest),starts)
        else:np.save(dest,starts)

def trunk(w,s):
    if s in PILOT:return job.load(rows_path(w,s,"none"))
    folder=base_dir(w,s); dest=folder/"trunk.json"
    if dest.exists():return job.load(dest)
    historical=job.load(rows_path(w,611,"none"))
    cfg=dict(historical["config"],seed=s,fseed=s,gckpt=str(folder/"trunk.pt"))
    temp=dest.with_suffix(".partial")
    assert not temp.exists()
    with dest.with_suffix(".log").open("w") as log:
        subprocess.run([sys.executable,"-I",str(ACQUIRE),*job.args(cfg,f"headroom-trunk-{w}-{s}",temp)],
                       stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,M46_WINDOW="128"))
    assert job.load(temp)["config"]==cfg and (folder/"trunk.pt").is_file()
    temp.replace(dest)
    return job.load(dest)

def common(s):
    flags=[np.array(list(trunk(w,s)["probes"]["0"]["per_fact_ok"]))=="1" for w in WIDTHS]
    ix=np.flatnonzero(flags[0]&flags[1])
    assert len(ix)>0
    return ix

def rehearse(w,s,ix,doses):
    ref=trunk(w,s)
    folder=base_dir(w,s)
    wanted=[d for d in doses if d and not (folder/f"r{d}.pt").exists()]
    if not wanted:return
    cfg=SimpleNamespace(**ref["config"]);cfg.l1_coeff_state=[cfg.l1_init]
    tokenizer=Tokenizer.from_file(str(paths(s)[0]/"tokenizer.json"))
    world=FactWorld(tokenizer,64,[1,2,4,8,16,32,64,128],512,seed=s,win=(.25,.75))
    state=torch.load(cfg.gckpt,map_location="cpu",weights_only=False)
    model=GPT(cfg).cuda();model.load_state_dict(state["model"])
    ok=world.evaluate(model,"cuda",384)["per_fact_ok"]
    assert ok==ref["probes"]["0"]["per_fact_ok"]
    examples=[]
    for i in ix:
        prompt,ans=world.prompt[i//5][i%5]
        examples.append((world.sep+prompt,ans))
    length=max(len(p)+len(a)-1 for p,a in examples)
    x=torch.zeros((len(ix),length),dtype=torch.long)
    y=torch.full_like(x,-100)
    for j,(prompt,ans) in enumerate(examples):
        seq=torch.tensor(prompt+ans)
        x[j,:len(seq)-1]=seq[:-1]
        y[j,len(prompt)-1:len(seq)-1]=seq[len(prompt):]
    x,y=x.cuda(),y.cuda()
    opt=torch.optim.SGD(model.parameters(),lr=.03)
    for d in range(1,max(wanted)+1):
        opt.zero_grad()
        logits=model(x)
        if isinstance(logits,tuple):logits=logits[0]
        loss=F.cross_entropy(logits.transpose(1,2).float(),y,reduction="none").sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if d in wanted:
            state["model"]={k:v.detach().cpu() for k,v in model.state_dict().items()}
            path=folder/f"r{d}.pt";temp=path.with_suffix(".partial")
            torch.save(state,temp);temp.replace(path)

def stream(s):
    pool,starts=paths(s)
    data=np.memmap(pool/"train.bin",np.uint16,"r")
    fed,src=hashlib.sha256(),hashlib.sha256()
    for offsets in np.load(starts):
        xy=data[offsets[:,None]+np.arange(513)].astype(np.int64)
        assert not (xy==0).any()
        src.update(xy.tobytes())
        fed.update(xy[:,:-1].tobytes());fed.update(xy[:,1:].tobytes())
    return fed.hexdigest(),src.hexdigest()

if __name__=="__main__":
    job.freeze(OUT/"PLAN.md");job.freeze(OUT/"setup.py")
    schedules()

