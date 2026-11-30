"""Test the support of the boundary intervention at each layer and patch the indirect path."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out/"engine/env"))
from model import GPT
from intervention import attention_mask

torch.set_num_threads(2)
old=out.parent/"prefix-mechanism/loss-control"
tokens=np.memmap(out/"engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
masks={key:attention_mask(key,"cpu") for key in ("split","continuous")}
# The furthest source directly visible from query q is q-127.
assert torch.equal(masks["split"][383:],masks["continuous"][383:])
assert not torch.equal(masks["split"][382],masks["continuous"][382])
rows=[]
with torch.no_grad():
    for seed in range(501,509):
        cfg=json.loads((old/f"runs/split-boundary/{seed}.json").read_text())["config"]
        model=GPT(SimpleNamespace(**cfg))
        model.load_state_dict(torch.load(cfg["gckpt"],map_location="cpu",weights_only=False)["model"])
        model.eval()
        starts=np.load(old/f"starts/{seed}.npy")
        for idx in (0,32,64,96):
            x=torch.tensor(tokens[starts[idx,:2,None]+np.arange(512)].astype(np.int64))
            def block(i,h,mode):
                layer=model.blocks[i];layer.attn.experiment_mask=masks[mode]
                return layer(h,model.cos[:512],model.sin[:512])
            def logits(h):return model.head(model.norm(h))
            trace={}
            for mode in masks:
                states=[model.emb(x)]
                for i in range(3):states.append(block(i,states[-1],mode))
                trace[mode]=states
            for i in (1,2,3):
                diff=(trace["continuous"][i]-trace["split"][i]).abs()
                assert diff[:,:256].max().item()<1e-5
                beyond=256+127*i
                if beyond<512: assert diff[:,beyond:].max().item()<1e-5
            cut=logits(trace["split"][3])[:,384:]
            full=logits(trace["continuous"][3])[:,384:]
            error=(full-cut).abs().mean().item()
            assert error>1e-5
            errors=[]
            for src,dst,ref in (("continuous","split",full),("split","continuous",cut)):
                swapped=trace[dst][2].clone()
                swapped[:,256:510]=trace[src][2][:,256:510]
                output=logits(block(2,swapped,dst))[:,384:]
                errors.append((output-ref).abs().max().item())
            assert max(errors)<1e-4
            rows.append(dict(seed=seed,step=idx,unchanged_direct_mask=True,far_mean_abs_logit_gap=error,
                             cut_with_continuous_states=errors[0],continuous_with_cut_states=errors[1]))
with (out/"propagation.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print("Far suffix logits, average initial absolute difference",np.mean([r["far_mean_abs_logit_gap"] for r in rows]),
      "maximum discrepancy after upstream replacement",max(max(r["cut_with_continuous_states"],r["continuous_with_cut_states"]) for r in rows))
