"""Run new seed-paired training branches and validate each completed result."""
import json
import os
from pathlib import Path
import subprocess
import sys
out=Path(__file__).resolve().parent
assert (out/"protocol.txt").is_file()
for seed in range(501,509):
    seed_hash=None
    for acq in (64,256):
        folder=out/f"acq{acq}"
        folder.mkdir(exist_ok=True)
        trunk=folder/f"trunk-{seed}.pt"
        initial=None
        for window in (64,128,256):
            tag=f"seed{seed}-w{window}"
            dest=folder/f"{tag}.jsonl"
            settings=dict(vocab=1024,d_model=192,n_layers=3,n_heads=6,dense_hidden=384,
                seed=seed,fseed=seed,seq_len=256,batch=16,lr=.008,mlr=.008,glrx=.0625,opt="muon",
                sched="const",warmup=20,facts=64,fkmax=128,fwlo=.25,fwhi=.75,freq_eval=0,
                clip=1.,mwd=0,gckpt=str(trunk))
            if not dest.exists():
                tmp=dest.with_suffix(".partial")
                if tmp.exists(): raise RuntimeError(f"Inspect incomplete output {tmp}")
                cmd=[sys.executable,"-I",str(out.parent/f"engine{acq}/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",tag,"--out",str(tmp),"--set",*(f"{k}={v}" for k,v in settings.items())]
                with dest.with_suffix(".log").open("w") as f:
                    subprocess.run(cmd,env={**os.environ,"M46_WINDOW":str(window)},stdout=f,stderr=subprocess.STDOUT,check=True)
                record=json.loads(tmp.read_text())
                assert len(record["probes"])==17 and record["window"]==window
                tmp.replace(dest)
            r=json.loads(dest.read_text())
            assert r["params"]==1500480 and r.get("acquisition_window",256)==acq and r["steps"]==512
            assert all(r["config"][k]==v for k,v in settings.items())
            if initial is None: initial=r["probes"]["0"]
            if seed_hash is None: seed_hash=r["phase2_hash"]
            assert r["probes"]["0"]==initial and r["phase2_hash"]==seed_hash
        print(f"Seed {seed}, acquisition {acq}: all 3 windows complete",flush=True)
