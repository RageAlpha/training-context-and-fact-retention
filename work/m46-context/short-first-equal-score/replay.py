"""Verify additional validation probes are read-only by re-running with the original short-acquisition trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys

out=Path(__file__).resolve().parent
folder=out/"replay-check"
folder.mkdir(exist_ok=True)
engine=out.parent/"matched-low-lr/acquisition/engine/env/train.py"
summary=[]
for window in (64,256):
    target=folder/f"seed401-w{window}.jsonl"
    instrumented=json.loads((out/"fresh/0.001"/target.name).read_text())
    c=instrumented["config"]
    keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
    if not target.exists():
        tmp=target.with_suffix(".partial")
        assert not tmp.exists()
        cmd=[sys.executable,"-I",str(engine),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",target.stem,"--out",str(tmp),"--set",*(f"{k}={c[k]}" for k in keys)]
        with target.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,env={**os.environ,"M46_WINDOW":str(window)},stdout=log,stderr=subprocess.STDOUT,check=True)
        tmp.replace(target)
    standard=json.loads(target.read_text())
    assert standard["config"]==c and standard["phase2_hash"]==instrumented["phase2_hash"]
    differences=sum(i!=j for step,v in standard["probes"].items() for i,j in zip(v["per_fact_ok"],instrumented["probes"][step]["per_fact_ok"]))
    summary.append(dict(seed=401,window=window,changed_answers=differences,web_loss_abs_diff=abs(standard["val_loss"]-instrumented["val_loss"])))
(out/"replay-check.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
