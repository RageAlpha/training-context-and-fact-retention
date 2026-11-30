import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parents[1]
PRIOR=TOP/"prospective-320-first8"
sys.path.insert(0,str(PRIOR))
from trial import args,load,train
import opt as optmod

def group(name):
    if ".attn." in name:return "attention"
    if ".ffn." in name:return "ffn"
    return "rest"

def branch(s,active,rest,k,trunk,weights,reference):
    folder=OUT/str(s)
    folder.mkdir(exist_ok=True)
    dest=folder/f"{active}-rest{rest}-k{k}.json"
    if dest.exists():return
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    cfg=trunk["config"]
    assert cfg["opt"]=="muon" and cfg["gsgd"]==0
    mode="continuous" if k else "split"
    os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==0)),M46_PREFIX=mode,M46_OMIT="none",
                      M46_STARTS=str(PRIOR/f"starts/{s}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    seen=[]
    real_step=optmod.MatOpt.step
    def partial_step(opt):
        if not seen: seen.append(opt.model)
        for pg in opt.param_groups:
            for p in pg["params"]:
                assert group(opt.names[id(p)]) in ("attention","ffn")
                if group(opt.names[id(p)])!=active:
                    p.grad=None
        return real_step(opt)
    optmod.MatOpt.step=partial_step
    flag=int(not rest)
    try:
        with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
            train.main(args(cfg,f"mask-{s}-{active}-{rest}-{k}",tmp)+[f"gfreeze={flag}"])
    finally:
        optmod.MatOpt.step=real_step
    model,=seen
    shifts={name:(p.detach().cpu()-weights[name]).abs().max().item() for name,p in model.named_parameters()}
    for name,amount in shifts.items():
        expected=(group(name)==active or (group(name)=="rest" and rest))
        assert (amount>0)==bool(expected),(name,amount)
    assert [sum(group(n)==g for n in shifts) for g in ("attention","ffn","rest")]==[6,9,9]
    r=load(tmp)
    assert r["probes"]["0"]==trunk["probes"]["0"] and r["config"]==dict(cfg,gfreeze=flag)
    for key in ("fed_sha256","phase2_hash","device","window","training_span","training_rows","route","omit","prefix_mode","midpoint_cut"):
        assert r[key]==reference[key]
    assert set(r["probes"])==set(map(str,range(0,129,8)))
    r.update(active_matrix_group=active,update_other=rest,max_abs_shift=shifts)
    tmp.write_text(json.dumps(r));tmp.replace(dest)

def main():
    frozen={rel:h for _,h,rel in (line.split() for line in (TOP/"FREEZE.md").read_text().splitlines())}
    assert hashlib.sha256((OUT/"PLAN.md").read_bytes()).hexdigest()==frozen[str((OUT/"PLAN.md").relative_to(TOP))]
    for s in range(1901,1909):
        trunk=load(PRIOR/f"trunks/{s}.json")
        before=torch.load(trunk["config"]["gckpt"],weights_only=False,map_location="cpu")["model"]
        refs={0:load(PRIOR/f"runs/m46-prospective-w320-s{s}-k0.json"),
              256:load(TOP/f"prospective-320-four-conditions/runs/m46-prospective-w320-s{s}-k256.json")}
        for rest in (0,1):
            for active in ("attention","ffn"):
                for k in refs:
                    branch(s,active,rest,k,trunk,before,refs[k])
        train._CK.clear()
        print(f"{s} audited",flush=True)
if __name__=="__main__":main()
