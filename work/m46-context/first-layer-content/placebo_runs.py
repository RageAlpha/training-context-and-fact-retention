from pathlib import Path
import subprocess
import sys
import time
root=Path(__file__).resolve().parent
for _ in range(320):
    if all((root/str(s)/"backward.json").exists() for s in range(1901,1909)):
        break
    time.sleep(2)
else:
    raise RuntimeError("Second cohort incomplete")
for seed in (3901,1901):
    subprocess.run([sys.executable,"-u",str(root/"content_trial.py"),str(seed),"fixed","constant"],check=True)
