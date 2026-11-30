"""Run two post-training arms for each of six short-window acquisition checkpoints."""
from pathlib import Path
import importlib.util

out = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paired_runner", out.parent / "run.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
paired.out = out
paired.engine = out / "engine/env/train.py"
for seed in range(101, 107):
    for window in (64, 256):
        paired.run(seed, 128, window)
