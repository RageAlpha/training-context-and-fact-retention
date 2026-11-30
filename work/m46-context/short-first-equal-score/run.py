"""Compare six post-acquisition conditions within each shared checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("stage",choices=("fresh",))
args=p.parse_args()
slot=base/args.stage
seeds=range(201,203) if args.stage=="pilot" else range(401,409)
if args.stage=="fresh":
    assert (base/"targets.json").exists() and (base/"protocol.txt").exists()
for seed in seeds:
    previous=base.parent/"confidence-matched/acq256/width128"
    trunk=(previous if args.stage=="pilot" else slot)/f"trunk-{seed}.pt"
    if args.stage=="pilot":
        assert trunk.exists()
    for rate in (.0005,.001,.002):
        for window in (64,256):
            folder=slot/str(rate)
            folder.mkdir(parents=True,exist_ok=True)
            target=folder/f"seed{seed}-w{window}.jsonl"
            cfg=dict(vocab=1024,d_model=128,n_layers=3,n_heads=4,dense_hidden=256,seed=seed,fseed=seed,
                     seq_len=256,batch=16,lr=.008,mlr=.008,glrx=rate/.008,opt="muon",sched="const",
                     warmup=20,facts=64,fkmax=128,fwlo=.25,fwhi=.75,freq_eval=0,clip=1.,mwd=0,gckpt=str(trunk))
            if not target.exists():
                tmp=target.with_suffix(".partial")
                if tmp.exists():
                    raise RuntimeError(f"Incomplete result: {tmp}")
                cmd=[sys.executable,"-I",str(base/"engine/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",target.stem,"--out",str(tmp),"--set",*(f"{k}={v}" for k,v in cfg.items())]
                with target.with_suffix(".log").open("w") as f:
                    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env={**os.environ,"M46_WINDOW":str(window)})
                r=json.loads(tmp.read_text())
                assert len(r["probes"])==65 and r["probes"]["128"]["web"]==r["val_loss"]
                tmp.replace(target)
            r=json.loads(target.read_text())
            assert r["acquisition_window"]==64 and r["window"]==window and all(r["config"][k]==v for k,v in cfg.items())
    print(f"{args.stage}: seed {seed} complete",flush=True)
