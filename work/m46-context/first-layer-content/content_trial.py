from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as attend

OUT = Path(__file__).resolve().parent
TOP = OUT.parent
sys.path.insert(0, str(TOP / "prospective-320-first8"))
from trial import args, load, score, train
from intervention import attention_mask, document_shifts
from model import rope

MODES = {"split", "self", "foreign", "empty", "scale", "forward", "backward", "keys", "foreignkeys", "foreignvalues","earlyscale","latescale","restore","fixed","constant"}

def attention(q, k, v, mode, shift, split, full, scale, placeholder=None):
    # First-half query rows always see their own unmodified history.
    left = attend(q[:, :, :256], k[:, :, :256], v[:, :, :256], attn_mask=split[:256, :256])
    key, value = k, v
    if mode in {"foreign","foreignkeys","foreignvalues","empty","keys"}:
        pk, pv = k[:, :, :256], v[:, :, :256]
        if mode in {"foreign","foreignkeys"}:
            pk = pk.roll(shift, 0)
        if mode in {"foreign","foreignvalues"}:
            pv = pv.roll(shift, 0)
        if mode == "empty":
            pk = torch.zeros_like(pk)
        if mode in {"empty","keys"}:
            pv = torch.zeros_like(pv)
        key = torch.cat((pk,k[:,:,256:]), dim=2)
        value = torch.cat((pv,v[:,:,256:]), dim=2)
    if placeholder is not None:
        pk,pv=placeholder
        key=torch.cat((pk.expand_as(k[:,:,:256]),k[:,:,256:]),dim=2)
        value=torch.cat((pv.expand_as(v[:,:,:256]),v[:,:,256:]),dim=2)
    cut = mode in {"split","scale","forward","backward","earlyscale","latescale"}
    right = attend(q[:,:,256:], key, value, attn_mask=(split if cut else full)[256:])
    if mode in {"scale","forward","backward","earlyscale","latescale"}:
        if mode in {"earlyscale","latescale"}:
            early = torch.arange(256, device=q.device)[:,None] < 8
            scale = torch.where(early if mode=="earlyscale" else ~early, scale, 1.)
        if mode == "forward":
            right = right.detach()*scale + (right-right.detach())
        elif mode == "backward":
            right = right.detach() + (right-right.detach())*scale
        else:
            right = right*scale
    if mode == "restore":
        # Preserve the prefix contribution and undo only the downweighting of local values.
        no_prefix_values = torch.cat((torch.zeros_like(v[:,:,:256]),v[:,:,256:]),dim=2)
        weighted_local = attend(q[:,:,256:],k,no_prefix_values,attn_mask=full[256:])
        local = attend(q[:,:,256:],k,v,attn_mask=split[256:])
        right = right + (local-weighted_local)
    return torch.cat((left,right),dim=2)

def run(seed,mode,base,pool,shifts):
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=True)
    dest=folder/f"{mode}.json"
    if dest.exists():return
    started=time.time()
    trunk=load(base/f"trunks/{seed}.json")
    ref=load(base/f"{seed}/read1.json" if seed>=3900 else TOP/f"width320-memory-strength/upper-layer-mechanism/{seed}/read1.json")
    full=attention_mask("continuous","cuda")
    split=attention_mask("split","cuda")
    scale=(torch.arange(1,257,device="cuda").clamp(max=128)/128)[:,None]
    counts=[0,0,0]
    mass_diagnostics=[]
    tokens=torch.from_numpy(np.load(OUT/"placebo-tokens.npy")).to("cuda") if mode=="fixed" else None
    weights=torch.from_numpy(np.load(OUT/"frequencies.npy")).to("cuda",torch.float32) if mode=="constant" else None
    original=train.GPT
    def construct(cfg):
        model=original(cfg)
        for i,b in enumerate(model.blocks):
            att=b.attn
            normal=att.forward
            def make(layer, module, ordinary):
                def forward(x,cos,sin,cap=None):
                    if getattr(module,"experiment_mask",None) is None:
                        return ordinary(x,cos,sin,cap)
                    assert torch.is_grad_enabled() and cap is None and x.shape[:2]==(8,512)
                    step=counts[layer]
                    counts[layer]+=1
                    assert torch.equal(module.experiment_mask,full)
                    if layer:
                        module.experiment_mask=split
                        return ordinary(x,cos,sin)
                    B,T,D=x.shape
                    q,k,v=module.qkv(x).view(B,T,3,module.h,module.dh).permute(2,0,3,1,4)
                    q,k=rope(q,cos,sin),rope(k,cos,sin)
                    if mode in {"keys","restore"} and step in (0,32,64,96):
                        with torch.no_grad():
                            qq=q[:,:,256:288].float()
                            logits=(qq @ k.float().transpose(-1,-2))/module.dh**0.5
                            local_share=logits.masked_fill(~full[256:288],-torch.inf).softmax(-1)[:,:,:,256:].sum(-1)
                            mass_diagnostics.append(dict(step=step,first=local_share[:,:,0].mean().item(),
                                                         first8=local_share[:,:,:8].mean().item(),
                                                         next24=local_share[:,:,8:].mean().item()))
                    placeholder=None
                    if mode=="fixed":
                        emb=model.blocks[0].n1(model.emb(tokens))
                        _,pk,pv=module.qkv(emb).view(1,256,3,module.h,module.dh).permute(2,0,3,1,4)
                        placeholder=(rope(pk,cos[:256],sin[:256]),pv)
                    if mode=="constant":
                        typical=weights @ model.blocks[0].n1(model.emb.weight)
                        pv=module.qkv(typical).view(3,module.h,module.dh)[2][None,:,None,:]
                        placeholder=(torch.zeros_like(pv),pv)
                    y=attention(q,k,v,mode,shifts[step],split,full,scale,placeholder)
                    return module.o(y.transpose(1,2).reshape(B,T,D))
                return forward
            att.forward=make(i,att,normal)
        return model
    train.DATASETS["fineweb_v1024"]=str(pool)
    train.GPT=construct
    os.environ.update(M46_WINDOW="128",M46_CUT="0",M46_PREFIX="continuous",M46_OMIT="none",
                      M46_STARTS=str(base/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    tmp=dest.with_suffix(".partial")
    try:
        with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
            train.main(args(trunk["config"],f"content-{seed}-{mode}",tmp))
    finally:
        train.GPT=original
    r=load(tmp)
    assert counts==[128]*3 and r["probes"]["0"]==trunk["probes"]["0"] and r["config"]==trunk["config"]
    assert all(r[k]==ref[k] for k in ("fed_sha256","phase2_hash","device","training_rows","training_span","window","route","omit"))
    assert set(r["probes"])==set(map(str,range(0,129,8)))
    r.update(mass_diagnostics=mass_diagnostics,mode=mode,started=started,finished=time.time(),calls=counts,shifts=list(shifts),retention=score(r)[0])
    tmp.write_text(json.dumps(r));tmp.replace(dest)

def main():
    base=TOP/("fresh-layer-reading" if sys.argv[1]=="3901" else "prospective-320-first8")
    pool=base/"reading-corpus" if sys.argv[1]=="3901" else TOP/"residual-positions/engine/data/fineweb_v1024"
    plan=OUT/"PLAN.md"
    assert any(line.split()[1:]==[hashlib.sha256(plan.read_bytes()).hexdigest(),str(plan.relative_to(TOP))] for line in (TOP/"FREEZE.md").read_text().splitlines())
    modes=sys.argv[2:]
    assert set(modes)<=MODES and modes and sys.argv[1] in {"1901","3901"}
    corpus=np.memmap(pool/"train.bin",dtype=np.uint16,mode="r")
    for seed in range(int(sys.argv[1]),int(sys.argv[1])+8):
        shifts=document_shifts(corpus,np.load(base/f"starts/{seed}.npy"))
        for mode in modes:
            run(seed,mode,base,pool,shifts)
        train._CK.clear()
        print(f"audited {seed} {modes}",flush=True)

if __name__=="__main__":
    main()
