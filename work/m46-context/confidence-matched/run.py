"""Reuse the two matched-low-lr trainers on eight new paired seeds."""
from pathlib import Path
import importlib.util

out = Path(__file__).resolve().parent
previous = out.parent / "matched-low-lr"
spec = importlib.util.spec_from_file_location("paired_runner", previous / "run.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)

for seed in range(201, 209):
    for acquisition, engine in ((64, previous/"acquisition/engine"), (256,out.parent/"engine")):
        paired.out = out / f"acq{acquisition}"
        paired.out.mkdir(exist_ok=True)
        paired.engine = engine / "env/train.py"
        for window in (64,256):
            paired.run(seed,128,window)
