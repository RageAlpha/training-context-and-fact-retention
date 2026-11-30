import json
from pathlib import Path
import subprocess
import os
import sys
from contextlib import redirect_stdout

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/"residual-positions"
sys.path.insert(0,str(ROOT/"read/env"))
import train
import facts
assert [r[0] for r in facts.REL]==["country","river","mount","dish","year"]
KEYS="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
def args(seed,tag,path,cfg):
    return ["--method","dense","--device","cuda","--steps","512","--threads","2","--eval_seqs","64","--data","fineweb_v1024","--tag",tag,"--out",str(path),"--set",*(f"{k}={cfg[k]}" for k in KEYS)]
def acquire(seed):
    p=ROOT/"trunks"
    p.mkdir(exist_ok=True)
    dest=p/f"{seed}.json"
    previous=json.loads((PRIOR/f"trunks/{seed}.json").read_text())
    cfg=dict(previous["config"],gckpt=str(p/f"{seed}.pt"))
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(ROOT/"acquire/env/train.py"),*args(seed,f"town-{seed}",tmp,cfg)]
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,env=dict(os.environ,M46_WINDOW="128"),stdout=log,stderr=subprocess.STDOUT,check=True)
        raw=json.loads(tmp.read_text())
        assert set(raw["facts_eval"]["acc_by_attr"])=={a[0] for a in facts.REL}
        assert raw["probes"]["0"]!=previous["probes"]["0"] and raw["config"]==cfg
        tmp.replace(dest)
    return json.loads(dest.read_text())
def run(seed,arm,trunk):
    d=ROOT/"runs"/arm
    d.mkdir(parents=True,exist_ok=True)
    dest=d/f"{seed}.json"
    source=json.loads((PRIOR/f"confirmation/{arm}/{seed}.json").read_text())
    mode,route,k=("continuous" if arm=="continuous-none" else "split"),"plain",8
    if arm.startswith("allnear"):
        route="near"
        k=int(arm.split("-")[1])
    if not dest.exists():
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        os.environ.update(M46_WINDOW="128",M46_CUT=str(int(mode=="split")),M46_PREFIX=mode,
                          M46_OMIT="none",M46_STARTS=str(PRIOR/f"starts/{seed}.npy"),RESIDUAL_ROUTE=route,RESIDUAL_K=str(k))
        with dest.with_suffix(".log").open("w") as f,redirect_stdout(f):train.main(args(seed,f"town-{arm}-{seed}",tmp,trunk["config"]))
        r=json.loads(tmp.read_text())
        assert r["probes"]["0"]==trunk["probes"]["0"] and len(r["probes"])==17
        assert r["config"]==trunk["config"] and r["fed_sha256"]==source["fed_sha256"] and r["phase2_hash"]==source["phase2_hash"]
        assert (r["prefix_mode"],r["route"],r["boundary_k"],r["omit"])==(mode,route,k,"none")
        assert r["params"]==1500480 and set(r["facts_eval"]["acc_by_attr"])=={a[0] for a in facts.REL}
        tmp.replace(dest)
if __name__=="__main__":
    for seed in range(611,619):
        trunk=acquire(seed)
        for arm in ("split-none","continuous-none","allnear-8","allnear-128"):run(seed,arm,trunk)
        train._CK.clear()
        print(f"Town seed {seed} complete",flush=True)
