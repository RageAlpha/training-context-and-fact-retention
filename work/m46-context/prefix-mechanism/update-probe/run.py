import json
import os
from pathlib import Path
import subprocess
import sys
out=Path(__file__).resolve().parent
base=out.parent/"loss-control"
refs=out.parent.parent/"segment-boundary-lr/0.001/acq256/split"
keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
(out/"runs").mkdir(exist_ok=True)
for s in range(501,509):
    cfg=json.loads((refs/f"seed{s}-w128.jsonl").read_text())["config"]
    dest=out/f"runs/{s}.json"
    tmp=dest.with_suffix(".partial")
    if not dest.exists():
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(out/"engine/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",f"update-{s}","--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in keys)]
        env=dict(os.environ,M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",M46_STARTS=str(base/f"starts/{s}.npy"))
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        r=json.loads(tmp.read_text())
        assert len(r["counter_updates"])==20
        tmp.replace(dest)
    print(s,flush=True)
