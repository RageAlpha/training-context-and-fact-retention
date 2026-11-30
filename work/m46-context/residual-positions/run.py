"""Resume one checkpoint per seed, using the same input stream in all arms."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/"prefix-mechanism/loss-control"
sys.path.insert(0,str(OUT/"engine/env"))
import train
KEYS="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
def run(seed, arm):
    discovery=seed<600
    folder=OUT/("discovery" if discovery else "confirmation")/arm
    dest=folder/f"{seed}.json"
    folder.mkdir(parents=True,exist_ok=True)
    src=(OLD/f"runs/split-boundary/{seed}.json" if discovery else OUT/f"trunks/{seed}.json")
    ref=json.loads(src.read_text())
    cfg=ref["config"]
    mode,omit,route,k="split","boundary","plain",8
    if arm.startswith(("near","far")):
        route,k=arm.split("-")
        k=int(k)
    else:
        mode,omit=arm.split("-")
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        schedule=(OLD if discovery else OUT)/f"starts/{seed}.npy"
        os.environ.update(M46_WINDOW="128",M46_CUT=str(int(mode=="split")),M46_PREFIX=mode,
                          M46_OMIT=omit,M46_STARTS=str(schedule),RESIDUAL_ROUTE=route,RESIDUAL_K=str(k))
        args=["--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",f"{arm}-{seed}","--out",str(tmp),"--set",*(f"{key}={cfg[key]}" for key in KEYS)]
        with dest.with_suffix(".log").open("w") as f, redirect_stdout(f):
            train.main(args)
        raw=json.loads(tmp.read_text())
        assert (raw["route"],raw["boundary_k"],raw["omit"],raw["prefix_mode"])==(route,k,omit,mode)
        assert raw["config"]==cfg and raw["probes"]["0"]==ref["probes"]["0"] and len(raw["probes"])==17
        if discovery:
            assert raw["fed_sha256"]==ref["fed_sha256"] and raw["phase2_hash"]==ref["phase2_hash"]
        tmp.replace(dest)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--first",type=int,required=True);p.add_argument("--last",type=int,required=True)
    p.add_argument("arms",nargs="+")
    a=p.parse_args()
    for s in range(a.first,a.last+1):
        for arm in a.arms: run(s,arm)
        train._CK.clear()
        print(f"Seed {s} complete",flush=True)
