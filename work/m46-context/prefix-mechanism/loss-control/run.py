from pathlib import Path
import json
import os
import subprocess
import sys
OUT=Path(__file__).resolve().parent
PARENT=OUT.parent
REF=PARENT.parent/"segment-boundary-lr/0.001"
ARMS=(("split","none"),("continuous","none"),("foreign","none"),("foreign_early","none"),
      ("split","boundary"),("continuous","boundary"),("split","placebo"),("continuous","placebo"))
KEYS="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
def run(s,mode,omit):
    folder=OUT/"runs"/(mode+"-"+omit)
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"{s}.json"
    tmp=dest.with_suffix(".partial")
    ref=json.loads((REF/f"acq256/split/seed{s}-w128.jsonl").read_text())
    cfg=ref["config"]
    assert Path(cfg["gckpt"]).is_file()
    if not dest.exists():
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(OUT/"engine/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",f"{mode}-{omit}-{s}","--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in KEYS)]
        env=dict(os.environ,M46_WINDOW="128",M46_CUT=str(int(mode=="split")),M46_PREFIX=mode,M46_OMIT=omit,M46_STARTS=str(OUT/f"starts/{s}.npy"))
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    raw=json.loads((dest if dest.exists() else tmp).read_text())
    assert raw["config"]==cfg and raw["probes"]["0"]==ref["probes"]["0"] and len(raw["probes"])==17
    assert (raw["omit"],raw["prefix_mode"])==(omit,mode)
    assert raw["phase2_hash"]!=ref["phase2_hash"]
    if not dest.exists(): tmp.replace(dest)
if __name__=="__main__":
    for s in range(501,509):
        for mode,omit in ARMS: run(s,mode,omit)
        print(f"New documents, seed {s} complete",flush=True)
