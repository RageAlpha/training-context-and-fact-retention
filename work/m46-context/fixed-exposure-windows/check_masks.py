"""Verify the intermediate attention window directly and reconstruct all fresh fact prompts."""
import hashlib
import json
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
out=Path(__file__).resolve().parent
engine=out/"engine256"
sys.path.insert(0,str(engine/"env"))
from model import Attention
from facts import FactWorld

torch.manual_seed(73)
torch.set_num_threads(2)
attention=Attention(128,4).eval()
pos=torch.arange(256)
angles=pos[:,None]*torch.linspace(.01,1,16)
x=torch.randn(1,256,128)
changed=x.clone()
changed[:,0]+=10
mask_results={}
with torch.no_grad():
    for w in (64,128,256):
        lag=pos[:,None]-pos[None,:]
        attention.experiment_mask=(lag>=0)&(lag<w)
        diff=(attention(changed,angles.cos(),angles.sin())-attention(x,angles.cos(),angles.sin())).abs()
        assert diff[:,w-1].max()>0
        if w<256: assert diff[:,w:].max()==0
        mask_results[w]=dict(last_visible_difference=diff[:,w-1].max().item(),outside_max=diff[:,w:].max().item() if w<256 else None)
tok=Tokenizer.from_file(str(engine/"data/fineweb_v1024/tokenizer.json"))
rows=[]
for seed in range(501,509):
    world=FactWorld(tok,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
    seqs=[world.sep+p+v for person in world.prompt for p,v in person]
    assert len(seqs)==320
    rows.append(dict(seed=seed,longest=max(len(s)-1 for s in seqs),questions_sha256=hashlib.sha256(json.dumps(seqs).encode()).hexdigest()))
assert max(r["longest"] for r in rows)<=64
(out/"mask-and-prompts.json").write_text(json.dumps(dict(masks=mask_results,prompts=rows),indent=2))
print("Verified three windows; longest scored prompt:",max(r["longest"] for r in rows))
