"""Replay checkpoints with a new post-acquisition learning rate; reuse earlier controls."""
import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
source = out.parent / "confidence-matched"
engines = {64:out.parent/"matched-low-lr/acquisition/engine",256:out.parent/"engine"}
for seed in range(201,209):
    for acq in (64,256):
        source_folder = source/f"acq{acq}"/"width128"
        checkpoint = source_folder/f"trunk-{seed}.pt"
        assert checkpoint.is_file()
        for window in (64,256):
            baseline = json.loads((source_folder/f"seed{seed}-w{window}.jsonl").read_text())
            orig = baseline["config"]
            assert orig["gckpt"] == str(checkpoint) and orig["glrx"]==.0625
            for rate in (.001,.002):
                folder=out/f"acq{acq}"/str(rate)
                folder.mkdir(parents=True,exist_ok=True)
                tag=f"seed{seed}-w{window}"
                target=folder/f"{tag}.jsonl"
                if target.exists():
                    row=json.loads(target.read_text())
                    assert row["config"]=={**orig,"glrx":rate/.008} and row["probes"]["0"]==baseline["probes"]["0"]
                    continue
                partial=target.with_suffix(".partial")
                if partial.exists():
                    raise RuntimeError(f"Incomplete output: {partial}")
                keys=("vocab","d_model","n_layers","n_heads","dense_hidden","seed","fseed","seq_len","batch","lr","mlr","glrx","opt","sched","warmup","facts","fkmax","fwlo","fwhi","freq_eval","clip","mwd","gckpt")
                cfg={k:orig[k] for k in keys}
                cfg["glrx"]=rate/.008
                cmd=[sys.executable,"-I",str(engines[acq]/"env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",tag,"--out",str(partial),"--set",*(f"{k}={v}" for k,v in cfg.items())]
                with (folder/f"{tag}.log").open("w") as log:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"M46_WINDOW":str(window)},check=True)
                row=json.loads(partial.read_text())
                assert row["config"]=={**orig,"glrx":rate/.008}
                assert row["phase2_hash"]==baseline["phase2_hash"] and row["probes"]["0"]==baseline["probes"]["0"]
                assert row["steps"]==512 and row["window"]==window and row.get("acquisition_window",256)==acq
                partial.replace(target)
    print(f"Completed 8 new branches for seed {seed}",flush=True)
