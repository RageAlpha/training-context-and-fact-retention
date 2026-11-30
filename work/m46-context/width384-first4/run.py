from contextlib import redirect_stdout
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TOP = ROOT.parent
OLD = TOP / "residual-positions"
READ = TOP / "town-facts/early/people/env"
ACQUIRE = TOP / "fixed-exposure-windows/engine256/env/train.py"
sys.path.insert(0, str(READ))
import train

KEYS = "vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
ARMS = ("split-none", "allnear-4", "continuous-none")
def reference(seed, arm):
    root = TOP/"town-facts/early/runs/people" if arm=="allnear-4" else OLD/"confirmation"
    return json.loads((root/arm/f"{seed}.json").read_text())

def args(cfg, tag, path):
    return ["--method","dense","--device","cuda","--steps","512","--threads","2",
            "--eval_seqs","64","--data","fineweb_v1024","--tag",tag,"--out",str(path),
            "--set",*(f"{k}={cfg[k]}" for k in KEYS)]

def acquire(s, model_width=384, output=ROOT):
    folder=output/"trunks"
    folder.mkdir(exist_ok=True)
    dest=folder/f"{s}.json"
    old=json.loads((OLD/f"trunks/{s}.json").read_text())
    cfg=dict(old["config"],d_model=model_width,n_heads=model_width//32,dense_hidden=2*model_width,gckpt=str(folder/f"{s}.pt"))
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(ACQUIRE),*args(cfg,f"width{model_width}-acq-{s}",tmp)]
        with dest.with_suffix(".log").open("w") as f:
            subprocess.run(cmd,env=dict(os.environ,M46_WINDOW="128"),stdout=f,stderr=subprocess.STDOUT,check=True)
        r=json.loads(tmp.read_text())
        assert r["config"]==cfg and r["params"]>old["params"] and Path(cfg["gckpt"]).exists()
        assert len(r["probes"]["0"]["per_fact_ok"])==320 and r["probes"]["0"]["per_fact_ok"].count("1")>0
        tmp.replace(dest)
    return json.loads(dest.read_text())

def run(s, arm, trunk, output=ROOT):
    model_width=trunk["config"]["d_model"]
    folder=output/"runs"/arm
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"{s}.json"
    if dest.exists(): return
    tmp=dest.with_suffix(".partial")
    assert not tmp.exists()
    mode="continuous" if arm=="continuous-none" else "split"
    route="near" if arm=="allnear-4" else "plain"
    width=4 if route=="near" else 8
    os.environ.update(M46_WINDOW="128",M46_CUT=str(int(mode=="split")),M46_PREFIX=mode,M46_OMIT="none",
                      M46_STARTS=str(OLD/f"starts/{s}.npy"),RESIDUAL_ROUTE=route,RESIDUAL_K=str(width))
    with dest.with_suffix(".log").open("w") as f, redirect_stdout(f):
        train.main(args(trunk["config"],f"width{model_width}-{arm}-{s}",tmp))
    r=json.loads(tmp.read_text())
    small=reference(s,arm)
    assert r["config"]==trunk["config"] and r["probes"]["0"]==trunk["probes"]["0"]
    assert (r["params"],r["window"],r["omit"],r["route"],r["prefix_mode"])==(trunk["params"],128,"none",route,mode)
    assert (r["phase2_hash"],r["fed_sha256"])==(small["phase2_hash"],small["fed_sha256"])
    assert len(r["probes"])==17
    tmp.replace(dest)

if __name__=="__main__":
    for seed in range(611,619):
        trunk=acquire(seed)
        for arm in ARMS: run(seed,arm,trunk)
        train._CK.clear()
        print(f"Seed {seed}, {trunk['params']} parameters, three arms complete",flush=True)
