"""Create independent fact-learning checkpoints, then replay each of four treatments."""
import json
import os
from pathlib import Path
import subprocess
import sys

out=Path(__file__).resolve().parent
m46=out.parent.parent
for seed in range(301,307):
    for acq in (64,256):
        engine=(m46/"matched-low-lr/acquisition/engine" if acq==64 else m46/"engine")/"env/train.py"
        checkpoint=out/f"acq{acq}"/f"trunk-{seed}.pt"
        for rate in (.0005,.002):
            folder=checkpoint.parent/str(rate)
            folder.mkdir(exist_ok=True,parents=True)
            for window in (64,256):
                tag=f"seed{seed}-w{window}"
                target=folder/f"{tag}.jsonl"
                settings=dict(vocab=1024,d_model=128,n_layers=3,n_heads=4,dense_hidden=256,seed=seed,
                    fseed=seed,seq_len=256,batch=16,lr=.008,mlr=.008,glrx=rate/.008,opt="muon",
                    sched="const",warmup=20,facts=64,fkmax=128,fwlo=.25,fwhi=.75,freq_eval=0,
                    clip=1.,mwd=0,gckpt=str(checkpoint))
                if not target.exists():
                    partial=target.with_suffix(".partial")
                    if partial.exists():
                        raise RuntimeError(f"Inspect incomplete output {partial}")
                    cmd=[sys.executable,"-I",str(engine),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",tag,"--out",str(partial),"--set",*(f"{k}={v}" for k,v in settings.items())]
                    with (folder/f"{tag}.log").open("w") as log:
                        subprocess.run(cmd,env={**os.environ,"M46_WINDOW":str(window)},stdout=log,stderr=subprocess.STDOUT,check=True)
                    record=json.loads(partial.read_text())
                    assert record["steps"]==512 and record["window"]==window
                    partial.replace(target)
                r=json.loads(target.read_text())
                assert all(r["config"][k]==v for k,v in settings.items()) and "128" in r["probes"]
        print(f"acquisition {acq} seed {seed} complete",flush=True)
