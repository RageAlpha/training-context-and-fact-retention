import json
import os
from pathlib import Path
import subprocess
import sys
OUT=Path(__file__).resolve().parent
BASE=OUT.parent/"segment-length-512"
REFERENCE=OUT.parent/"segment-boundary-lr/0.001"
KEYS="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()

def run(seed,acq,mode):
    layout="split" if mode=="split" else "continuous"
    ref=json.loads((REFERENCE/f"acq{acq}/{layout}/seed{seed}-w128.jsonl").read_text())
    cfg=ref["config"]
    assert cfg["lr"]*cfg["glrx"]==0.001 and Path(cfg["gckpt"]).is_file()
    folder=OUT/"runs"/mode
    folder.mkdir(parents=True,exist_ok=True)
    tag=f"seed{seed}-acq{acq}"
    dest=folder/f"{tag}.json"
    tmp=dest.with_suffix(".partial")
    if not dest.exists():
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(OUT/"engine/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",tag,"--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in KEYS)]
        env=dict(os.environ,M46_WINDOW="128",M46_CUT=str(int(mode=="split")),M46_PREFIX=mode,M46_STARTS=str(BASE/f"starts/{seed}.npy"))
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    raw=json.loads((dest if dest.exists() else tmp).read_text())
    assert raw["config"]==cfg and raw["phase2_hash"]==ref["phase2_hash"] and raw["probes"]["0"]==ref["probes"]["0"]
    assert raw["prefix_mode"]==mode and len(raw["probes"])==17
    if mode in ("split","continuous"):
        assert raw["probes"]==ref["probes"] and raw["val_loss"]==ref["val_loss"]
    if not dest.exists(): tmp.replace(dest)

if __name__=="__main__":
    for control in ("split","continuous"):
        run(501,64,control)
    for seed in range(501,509):
        for acq in (64,256):
            for mode in ("foreign","early","late"):
                run(seed,acq,mode)
        print(f"Seed {seed} complete",flush=True)
