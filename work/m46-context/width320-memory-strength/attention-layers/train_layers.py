import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parents[1]
sys.path.insert(0,str(OUT.parent/"attention-ffn"))
from run_split import PRIOR, args, load, train, optmod

def frozen_names(layer):
    return {f"blocks.{layer-1}.attn.{proj}.weight" for proj in ("qkv","o")}

def run(seed,layer,k,trunk,initial,ref,output=OUT):
    layers=(layer,) if isinstance(layer,int) else tuple(layer)
    layer_label="".join(map(str,layers))
    folder=output/str(seed)
    folder.mkdir(exist_ok=True)
    dest=folder/f"layer{layer_label}-k{k}.json"
    if dest.exists():return
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    cfg=trunk["config"]
    assert cfg["gfreeze"]==0 and cfg["opt"]=="muon"
    os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==0)),M46_PREFIX="continuous" if k else "split",
                      M46_OMIT="none",M46_STARTS=str(PRIOR/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    banned=set().union(*(frozen_names(i) for i in layers))
    real_step=optmod.MatOpt.step
    seen=[]
    nsteps=0
    def step(opt):
        nonlocal nsteps
        if not seen: seen.append(opt.model)
        blocked=set()
        for pg in opt.param_groups:
            for p in pg["params"]:
                name=opt.names[id(p)]
                if name in banned:
                    assert p.grad is not None
                    p.grad=None
                    blocked.add(name)
        assert blocked==banned
        nsteps+=1
        return real_step(opt)
    optmod.MatOpt.step=step
    try:
        with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
            train.main(args(cfg,f"attn-layer{layer_label}-seed{seed}-k{k}",tmp))
    finally:
        optmod.MatOpt.step=real_step
    model,=seen
    moves={n:(p.detach().cpu()-initial[n]).abs().max().item() for n,p in model.named_parameters()}
    assert len(moves)==24 and {n for n,v in moves.items() if v==0}==banned and nsteps==128
    r=load(tmp)
    assert r["config"]==cfg and r["probes"]["0"]==trunk["probes"]["0"]
    assert set(r["probes"])==set(map(str,range(0,129,8)))
    for key in ("fed_sha256","phase2_hash","device","training_rows","training_span","window","route","omit","prefix_mode","midpoint_cut"):
        assert r[key]==ref[key]
    r.update(frozen_layer=layer,steps_verified=nsteps,max_abs_shift=moves)
    tmp.write_text(json.dumps(r));tmp.replace(dest)

def main():
    manifest={rel:h for _,h,rel in (line.split() for line in (TOP/"FREEZE.md").read_text().splitlines())}
    path=OUT/"PLAN.md"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[str(path.relative_to(TOP))]
    for seed in range(1901,1909):
        trunk=load(PRIOR/f"trunks/{seed}.json")
        initial=torch.load(trunk["config"]["gckpt"],weights_only=False,map_location="cpu")["model"]
        refs={0:load(PRIOR/f"runs/m46-prospective-w320-s{seed}-k0.json"),
              256:load(TOP/f"prospective-320-four-conditions/runs/m46-prospective-w320-s{seed}-k256.json")}
        for layer in (1,2,3):
            for k,ref in refs.items():run(seed,layer,k,trunk,initial,ref)
        train._CK.clear()
        print(f"{seed} complete",flush=True)
if __name__=="__main__":main()
