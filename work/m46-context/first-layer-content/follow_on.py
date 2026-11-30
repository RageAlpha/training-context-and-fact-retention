from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
# Use one GPU worker at a time. Start the next block as soon as all screening runs are durable.
for _ in range(180):
    if all((root/str(s)/f"{m}.json").exists() for s in range(3901,3909)
           for m in ("split","self","foreign","empty","scale")):
        break
    time.sleep(2)
else:
    raise RuntimeError("Screen incomplete")
for seed,modes in ((3901,["keys","restore","forward","backward"]),
                   (1901,["split","self","foreign","keys","restore","scale","forward","backward"])):
    subprocess.run([sys.executable,"-u",str(root/"content_trial.py"),str(seed),*modes],check=True)
