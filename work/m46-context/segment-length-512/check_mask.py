"""Validate the boundary intervention against two independent half-sequence passes."""
import json,sys
from types import SimpleNamespace
from pathlib import Path
import torch
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out/"engine/env"))
from model import GPT
from masks import allowed

torch.set_num_threads(2)
base=out.parent/"fixed-exposure-windows/width192/acq256"
cfg=json.loads((base/"seed501-w128.jsonl").read_text())["config"]
m=GPT(SimpleNamespace(**cfg))
m.load_state_dict(torch.load(base/"trunk-501.pt",map_location="cpu",weights_only=False)["model"])
m.eval()
train=np.memmap(out/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
start=np.load(out/"starts/501.npy")[0,0]
sample=torch.tensor(np.array(train[start:start+513],dtype=np.int64)).unsqueeze(0)
x,y=sample[:,:-1],sample[:,1:]
def mask_layers(mask):
    for block in m.blocks: block.attn.experiment_mask=mask
def gradients():
    return torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None])
checks={}
for window in (128,256):
    split=allowed(window,True)
    full=allowed(window,False)
    assert not split[256:,:256].any() and full[256:,:256].any()
    assert (split & ~full).sum()==0
    rows=split[:256,:256]
    mask_layers(split)
    tiled=m(x).detach()
    m.zero_grad(set_to_none=True)
    m(x,y)[1].mean().backward()
    grad=gradients()
    m.zero_grad(set_to_none=True)
    mask_layers(rows)
    halves=torch.cat([m(x[:,:256]),m(x[:,256:])],dim=1).detach()
    loss=(m(x[:,:256],y[:,:256])[1].mean()+m(x[:,256:],y[:,256:])[1].mean())/2
    loss.backward()
    logit_diff=(tiled-halves).abs().max().item()
    gd=((grad-gradients()).norm()/grad.norm()).item()
    assert logit_diff<.001 and gd<1e-4
    changed=x.clone()
    changed[:,250]=(changed[:,250]+7)%cfg["vocab"]
    with torch.no_grad():
        mask_layers(split)
        cut_remote=(m(changed)[:,256:]-m(x)[:,256:]).abs().max().item()
        mask_layers(full)
        continuous_remote=(m(changed)[:,256:]-m(x)[:,256:]).abs().max().item()
    assert cut_remote==0 and continuous_remote>0
    checks[window]=dict(split_logit_error=logit_diff,split_relative_gradient_error=gd,
        cut_remote=cut_remote,continuous_remote=continuous_remote)
for cut in (False,True):
    diff=allowed(256,cut).sum(1)-allowed(128,cut).sum(1)
    checks["split" if cut else "continuous"]=dict(extra_context_positions=int((diff>0).sum()),mean_extra_visible_keys=diff.float().mean().item())
(out/"mask-check.json").write_text(json.dumps(checks,indent=2))
print(checks)
