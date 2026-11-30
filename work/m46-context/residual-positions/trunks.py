"""Train the independent fact-acquisition trunks via the original 256-token trainer."""
from pathlib import Path
import sys
import os
import json
import subprocess
from run import OUT, OLD, KEYS, run, train

source=OUT.parent/"fixed-exposure-windows/engine256/env/train.py"
folder=OUT/"trunks"
folder.mkdir(exist_ok=True)
template=json.loads((OLD/"runs/split-boundary/501.json").read_text())["config"]
for seed in range(611,619):
    trunk=folder/f"{seed}.pt"
    dest=folder/f"{seed}.json"
    tmp=dest.with_suffix(".partial")
    cfg=dict(template,seed=seed,fseed=seed,gckpt=str(trunk))
    if not dest.exists():
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(source),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",f"acquire-{seed}","--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in KEYS)]
        with dest.with_suffix(".log").open("w") as f:
            subprocess.run(cmd,env=dict(os.environ,M46_WINDOW="128"),stdout=f,stderr=subprocess.STDOUT,check=True)
        raw=json.loads(tmp.read_text())
        assert raw["config"]==cfg and raw["params"]==1500480 and trunk.exists()
        tmp.replace(dest)
    for arm in ("split-boundary","continuous-boundary","split-none","continuous-none"):
        run(seed,arm)
    train._CK.clear()
    print(f"Independent seed {seed} baseline complete",flush=True)
