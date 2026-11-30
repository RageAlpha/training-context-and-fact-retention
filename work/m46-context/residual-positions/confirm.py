"""Run both directional interventions after selecting K on discovery seeds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from run import OUT, run, train

p=argparse.ArgumentParser()
p.add_argument("--k",type=int)
opts=p.parse_args()
choice=json.loads((OUT/"discovery/choice.json").read_text())
k=opts.k if opts.k else choice["k"]
for seed in range(611,619):
    trunk=OUT/f"trunks/{seed}.json"
    while not trunk.exists():
        time.sleep(10)
    for direction in ("near","far"):run(seed,f"{direction}-{k}")
    train._CK.clear()
    subprocess.run([sys.executable,str(OUT/"full-targets/run_full.py"),"--k",str(k),"--seed",str(seed)],check=True)
    subprocess.run([sys.executable,str(OUT/"foreign/run_foreign.py"),"--k",str(k),"--seed",str(seed)],check=True)
    print(f"Both directions and both target budgets complete for seed {seed}, K={k}",flush=True)
