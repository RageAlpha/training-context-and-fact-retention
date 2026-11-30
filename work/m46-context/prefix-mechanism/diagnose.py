"""Paired forward probes on frozen trunks, before the first new-text update."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from intervention import attention_mask, change_prefix, document_shifts
from run import BASE, OUT, REFERENCE
sys.path.insert(0,str(OUT/"engine/env"))
from model import GPT

torch.set_num_threads(2)
corpus=np.memmap(BASE/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
modes=("split","continuous","foreign","early","late")
masks={m:attention_mask(m,"cpu") for m in modes}
assert torch.equal(masks["late"] | masks["early"],masks["continuous"])
assert torch.equal(masks["late"] & masks["early"],masks["split"])
bands=((0,256),(256,264),(264,288),(288,384),(384,512))
rows=[]
with torch.no_grad():
    for seed in range(501,509):
        starts=np.load(BASE/f"starts/{seed}.npy")
        shifts=document_shifts(corpus,starts)
        for acq in (64,256):
            cfg=json.loads((REFERENCE/f"acq{acq}/split/seed{seed}-w128.jsonl").read_text())["config"]
            model=GPT(SimpleNamespace(**cfg))
            model.load_state_dict(torch.load(cfg["gckpt"],map_location="cpu",weights_only=False)["model"])
            model.eval()
            for step in range(0,128,16):
                batch=torch.tensor(corpus[starts[step,:,None]+np.arange(513)].astype(np.int64))
                x,y=batch[:,:-1],batch[:,1:]
                base_loss=None
                for mode in modes:
                    a,b=change_prefix(x,y,shifts[step]) if mode=="foreign" else (x,y)
                    for block in model.blocks: block.attn.experiment_mask=masks[mode]
                    loss=model(a,b)[1]
                    if mode=="split": base_loss=loss
                    prefix_loss=loss[:,:256]
                    if mode=="foreign": prefix_loss=prefix_loss.roll(-shifts[step],0)
                    assert torch.allclose(prefix_loss,base_loss[:,:256],atol=1e-4,rtol=1e-5)
                    for low,high in bands:
                        rows.append(dict(seed=seed,acq=acq,batch=step,mode=mode,start=low,end=high,nll=loss[:,low:high].mean().item()))
with (OUT/"frozen-prediction.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(f"Saved {len(rows)} frozen-trunk measurements.")
