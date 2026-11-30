"""Run the two original model configurations on shared, previously unused seeds."""
import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
engine = out.parent / "engine/env/train.py"

def run(seed, width, window):
    folder = out / f"width{width}"
    folder.mkdir(exist_ok=True)
    tag = f"seed{seed}-w{window}"
    target = folder / f"{tag}.jsonl"
    if target.exists():
        record = json.loads(target.read_text())
        assert record["config"]["d_model"] == width and record["config"]["seed"] == seed
        assert record["window"] == window and record["steps"] == 512 and "128" in record["probes"]
        return
    checkpoint = folder / f"trunk-{seed}.pt"
    settings = dict(vocab=1024, d_model=width, n_layers=3, n_heads=width//32,
                    dense_hidden=2*width, seed=seed, fseed=seed, seq_len=256, batch=16,
                    lr=.008, mlr=.008, glrx=.0625, opt="muon", sched="const", warmup=20,
                    facts=64, fkmax=128, fwlo=.25, fwhi=.75, freq_eval=0, clip=1., mwd=0,
                    gckpt=str(checkpoint))
    partial = target.with_suffix(".partial")
    if partial.exists():
        raise RuntimeError(f"Partial output at {partial}")
    cmd = [sys.executable, "-I", str(engine), "--method", "dense", "--device", "cuda",
           "--data", "fineweb_v1024", "--steps", "512", "--threads", "2", "--eval_seqs", "64",
           "--tag", tag, "--out", str(partial), "--set", *(f"{k}={v}" for k,v in settings.items())]
    with (folder / f"{tag}.log").open("w") as log:
        subprocess.run(cmd, env={**os.environ, "M46_WINDOW":str(window)}, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    record = json.loads(partial.read_text())
    assert record["steps"] == 512 and "128" in record["probes"]
    partial.replace(target)
    print(f"width={width} seed={seed} window={window} completed", flush=True)

if __name__ == "__main__":
    for seed in range(101,107):
        for width in (128,192):
            for window in (64,256):
                run(seed,width,window)
