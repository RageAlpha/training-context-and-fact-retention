import subprocess,sys,time
from run import OUT,run,train
for seed in range(611,619):
    while not (OUT/f"trunks/{seed}.json").exists():time.sleep(10)
    for route in ("near","far"):run(seed,f"{route}-128")
    train._CK.clear()
    for k in (8,128):
        subprocess.run([sys.executable,str(OUT/"full-targets/run_full.py"),"--seed",str(seed),"--k",str(k)],check=True)
    print(f"Precision seed {seed} complete",flush=True)
