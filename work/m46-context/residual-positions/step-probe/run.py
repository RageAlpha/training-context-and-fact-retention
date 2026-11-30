import json, os, sys
from contextlib import redirect_stdout
from pathlib import Path
out=Path(__file__).resolve().parent
source=out.parent.parent/"prefix-mechanism/loss-control"
sys.path.insert(0,str(out/"engine/env"))
import train
keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
folder=out/"runs"
folder.mkdir(exist_ok=True)
for seed in range(501,509):
    cfg=json.loads((source/f"runs/split-boundary/{seed}.json").read_text())["config"]
    dest=folder/f"{seed}.json"
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        args=["--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",str(seed),"--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in keys)]
        os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="boundary",M46_STARTS=str(source/f"starts/{seed}.npy"))
        with dest.with_suffix(".log").open("w") as f, redirect_stdout(f): train.main(args)
        r=json.loads(tmp.read_text())
        assert len(r["swaps"])==64 and r["config"]==cfg
        tmp.replace(dest)
    train._CK.clear()
    print(seed,flush=True)
