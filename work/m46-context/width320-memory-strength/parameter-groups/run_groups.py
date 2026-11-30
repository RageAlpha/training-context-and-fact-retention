from pathlib import Path
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
import torch

OUT=Path(__file__).resolve().parent
TOP=OUT.parents[1]
PRIOR=TOP/"prospective-320-first8"
sys.path.insert(0,str(PRIOR))
from trial import args,load,train
import opt as optmod

def main():
    frozen={rel:h for _,h,rel in [line.split() for line in (TOP/"FREEZE.md").read_text().splitlines()]}
    assert hashlib.sha256((OUT/"PLAN.md").read_bytes()).hexdigest()==frozen[str((OUT/"PLAN.md").relative_to(TOP))]
    for s in range(1901,1909):
        folder=OUT/str(s);folder.mkdir(exist_ok=True)
        tr=load(PRIOR/f"trunks/{s}.json")
        cfg=tr["config"]
        before=torch.load(cfg["gckpt"],weights_only=False,map_location="cpu")["model"]
        base=load(PRIOR/f"runs/m46-prospective-w320-s{s}-k0.json")
        for group in (1,2):
            for k in (0,256):
                dest=folder/f"g{group}-k{k}.json"
                if dest.exists():continue
                mode="continuous" if k else "split"
                os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==0)),M46_PREFIX=mode,M46_OMIT="none",
                                  M46_STARTS=str(PRIOR/f"starts/{s}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
                observed=[]
                builder=train.GPT
                def capture(c):
                    model=builder(c);observed.append(model);return model
                train.GPT=capture
                tmp=dest.with_suffix(".partial");assert not tmp.exists()
                try:
                    with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
                        train.main(args(cfg,f"group-{s}-{group}-{k}",tmp)+[f"gfreeze={group}"])
                finally:
                    train.GPT=builder
                model,=observed
                mats={n for n,_ in optmod.mats_params(model)}
                moves={"matrix":{},"other":{}}
                for name,p in model.named_parameters():
                    amount=(p.detach().cpu()-before[name].cpu()).abs().max().item()
                    typ="matrix" if name in mats else "other"
                    moves[typ][name]=amount
                frozen_group="other" if group==1 else "matrix"
                assert max(moves[frozen_group].values())==0
                assert max(moves["matrix" if group==1 else "other"].values())>0
                r=load(tmp)
                assert r["config"]==dict(cfg,gfreeze=group) and r["probes"]["0"]==tr["probes"]["0"]
                assert (r["phase2_hash"],r["fed_sha256"])==(base["phase2_hash"],base["fed_sha256"])
                assert (r["prefix_mode"],r["midpoint_cut"],r["route"],r["omit"])==(mode,k==0,"plain","none")
                r["max_abs_shift_by_parameter"]=moves
                tmp.write_text(json.dumps(r));tmp.replace(dest)
                del model,observed
        train._CK.clear()
        print(f"{s} audited",flush=True)
if __name__=="__main__":main()
