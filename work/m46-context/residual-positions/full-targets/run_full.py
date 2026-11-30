from contextlib import redirect_stdout
import argparse
import json
import os
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(here/"engine/env"))
import train
p=argparse.ArgumentParser()
p.add_argument("--k",type=int,required=True);p.add_argument("--seed",type=int,required=True)
a=p.parse_args()
cfg=json.loads((root/f"trunks/{a.seed}.json").read_text())["config"]
keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
for route in (("near",) if a.k==8 else ("near","far")):
    arm=f"all{route}-{a.k}"
    d=root/"confirmation"/arm
    d.mkdir(parents=True,exist_ok=True)
    dest=d/f"{a.seed}.json"
    if dest.exists():continue
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                      M46_STARTS=str(root/f"starts/{a.seed}.npy"),RESIDUAL_ROUTE=route,RESIDUAL_K=str(a.k))
    args=["--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",arm,"--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in keys)]
    with dest.with_suffix(".log").open("w") as f,redirect_stdout(f):train.main(args)
    row=json.loads(tmp.read_text())
    assert (row["route"],row["boundary_k"],row["omit"],row["config"])==(route,a.k,"none",cfg)
    assert len(row["probes"])==17
    tmp.replace(dest)
