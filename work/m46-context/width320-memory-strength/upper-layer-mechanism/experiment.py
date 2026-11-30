from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parents[1]
sys.path.insert(0,str(OUT.parent/"attention-layers"))
import train_layers as prior
from intervention import attention_mask

def mixed(seed,opened,trunk,initial,ref,output=OUT,starts=None,tag=None):
    code="".join(map(str,opened)) or "0"
    folder=output/str(seed)
    folder.mkdir(exist_ok=True)
    dest=folder/f"read{code}.json"
    if dest.exists():return
    started=time.time()
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    expected={i:attention_mask("continuous" if i in opened else "split","cuda") for i in (1,2,3)}
    full=attention_mask("continuous","cuda")
    counts={i:0 for i in expected}
    seen=[]
    original=prior.train.GPT
    def construct(cfg):
        model=original(cfg)
        seen.append(model)
        def hook(i):
            def apply(attn,args):
                mask=getattr(attn,"experiment_mask",None)
                if mask is None:return
                assert torch.is_grad_enabled() and args[0].shape[:2]==(8,512)
                assert torch.equal(mask,full)
                attn.experiment_mask=expected[i]
                counts[i]+=1
            return apply
        for i,block in enumerate(model.blocks,1):
            block.attn.register_forward_pre_hook(hook(i))
        return model
    os.environ.update(M46_WINDOW="128",M46_CUT="0",M46_PREFIX="continuous",M46_OMIT="none",
                      M46_STARTS=str(starts if starts is not None else prior.PRIOR/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    prior.train.GPT=construct
    try:
        with dest.with_suffix(".log").open("w") as f,redirect_stdout(f):
            prior.train.main(prior.args(trunk["config"],tag or f"direct-read{code}-{seed}",tmp))
    finally:
        prior.train.GPT=original
    model,=seen
    shifts={n:(p.detach().cpu()-initial[n]).abs().max().item() for n,p in model.named_parameters()}
    assert len(shifts)==24 and min(shifts.values())>0 and set(counts.values())=={128}
    r=prior.load(tmp)
    assert r["config"]==trunk["config"] and r["probes"]["0"]==trunk["probes"]["0"]
    for key in ("fed_sha256","phase2_hash","window","device","training_span","training_rows","route","omit"):
        assert r[key]==ref[key]
    r.update(started=started,finished=time.time(),direct_reads=list(opened),audited_calls=counts,max_abs_shift=shifts,
             cross_edges={i:int(e[256:,:256].sum().item()) for i,e in expected.items()})
    assert all((r["cross_edges"][i]>0)==(i in opened) for i in counts)
    tmp.write_text(json.dumps(r));tmp.replace(dest)

def main():
    plan=OUT/"PLAN.md"
    freezes={rel:h for _,h,rel in (line.split() for line in (TOP/"FREEZE.md").read_text().splitlines())}
    assert hashlib.sha256(plan.read_bytes()).hexdigest()==freezes[str(plan.relative_to(TOP))]
    for seed in range(1901,1909):
        trunk=prior.load(prior.PRIOR/f"trunks/{seed}.json")
        weights=torch.load(trunk["config"]["gckpt"],weights_only=False,map_location="cpu")["model"]
        refs={0:prior.load(prior.PRIOR/f"runs/m46-prospective-w320-s{seed}-k0.json"),
              256:prior.load(TOP/f"prospective-320-four-conditions/runs/m46-prospective-w320-s{seed}-k256.json")}
        for pair in ((2,3),(1,2),(1,3)):
            for k,ref in refs.items():
                prior.run(seed,pair,k,trunk,weights,ref,output=OUT)
        for opened in ((1,),(2,3)):mixed(seed,opened,trunk,weights,refs[256])
        prior.train._CK.clear()
        print(f"{seed} complete",flush=True)
if __name__=="__main__":main()
