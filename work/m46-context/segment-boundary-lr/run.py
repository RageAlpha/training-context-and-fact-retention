"""Paired continuation on the unchanged 512-token trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "segment-length-512"
KEYS = "vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()

def run_arm(seed, acquisition, layout, rate):
    arm = Path(f"acq{acquisition}") / layout / f"seed{seed}-w128.jsonl"
    ref = json.loads((BASE / arm).read_text())
    cfg = ref["config"].copy()
    assert cfg["lr"] == cfg["mlr"] == 0.008 and cfg["sched"] == "const"
    assert Path(cfg["gckpt"]).is_file()
    cfg["glrx"] = rate / cfg["lr"]
    folder = OUT / str(rate) / arm.parent
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / arm.name
    partial = dest.with_suffix(".partial")
    if not dest.exists():
        cmd = [sys.executable, "-I", str(BASE / "engine/env/train.py"), "--method", "dense",
               "--device", "cuda", "--data", "fineweb_v1024", "--steps", "512", "--threads", "2",
               "--eval_seqs", "64", "--tag", f"seed{seed}-w128-lr{rate}-{layout}",
               "--out", str(partial), "--set", *(f"{k}={cfg[k]}" for k in KEYS)]
        assert not partial.exists()
        env = dict(os.environ, M46_WINDOW="128", M46_CUT=str(int(layout == "split")),
                   M46_STARTS=str(BASE / "starts" / f"{seed}.npy"))
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    row = json.loads((dest if dest.exists() else partial).read_text())
    assert row["config"] == cfg and row["phase2_hash"] == ref["phase2_hash"]
    assert row["probes"]["0"] == ref["probes"]["0"] and row["probes"].keys() == ref["probes"].keys()
    for k in ("midpoint_cut", "training_span", "training_rows", "window", "steps", "params"):
        assert row[k] == ref[k]
    if not dest.exists():
        partial.replace(dest)

if __name__ == "__main__":
    for seed in range(501, 509):
        for rate in (0.001, 0.002):
            for acquisition in (64, 256):
                for layout in ("split", "continuous"):
                    run_arm(seed, acquisition, layout, rate)
        print(f"{seed}: eight new arms complete", flush=True)
