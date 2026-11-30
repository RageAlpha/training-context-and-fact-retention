"""Independent gradient identity and forward-effect checks on a real acquisition trunk."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/"engine/env"))
from model import GPT
from intervention import attention_mask

torch.set_num_threads(2)
old=here.parent/"prefix-mechanism/loss-control"
ref=json.loads((old/"runs/split-boundary/501.json").read_text())
cfg=ref["config"]
model=GPT(SimpleNamespace(**cfg))
model.load_state_dict(torch.load(cfg["gckpt"],map_location="cpu",weights_only=False)["model"])
model.eval()
tokens=np.memmap(here/"engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
starts=np.load(old/"starts/501.npy")[0,:2]
xy=torch.tensor(tokens[starts[:,None]+np.arange(513)].astype(np.int64))
x,y=xy[:,:-1],xy[:,1:]
p=list(model.parameters())
def losses(mode):
    for b in model.blocks:b.attn.experiment_mask=attention_mask(mode,"cpu")
    return model(x,y)[1]
def flat_grad(value):
    return torch.cat([v.reshape(-1) for v in torch.autograd.grad(value,p,retain_graph=True)])
a=losses("split");b=losses("continuous")
assert torch.allclose(a[:,:256],b[:,:256],rtol=1e-5,atol=1e-5)
pos=torch.arange(512)
rows=[]
for omitted in (0,8):
    keep=(pos<256)|(pos>=256+omitted)
    assert int(keep.sum())==512-omitted
    def grad(l): return flat_grad(l[:,keep].mean())
    cut,true=grad(a),grad(b)
    for k in (16,32,64,128):
        near=(pos>=256+omitted)&(pos<256+k)
        far=pos>=256+k
        assert not (near&far).any()
        assert int((near|far).sum())==256-omitted
        g1=grad(torch.where(near,b,a));g2=grad(torch.where(far,b,a))
        error=float((g1+g2-cut-true).norm()/(true-cut).norm())
        assert error<.0002,error
        rows.append(dict(omitted=omitted,width=k,targets=int(keep.sum()),relative_gradient_error=error))
(here/"gradient-check.json").write_text(json.dumps(rows,indent=2))
print("Max relative gradient discrepancy",max(r["relative_gradient_error"] for r in rows))
