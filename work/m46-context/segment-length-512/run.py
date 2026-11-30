"""Resume each existing trunk with four matched post-acquisition conditions."""
from pathlib import Path
import subprocess,sys,os,json
out=Path(__file__).resolve().parent
old=out.parent/"fixed-exposure-windows/width192"
for seed in range(501,509):
    batch=None
    for acq in (64,256):
        base=old/f"acq{acq}"
        trunk=base/f"trunk-{seed}.pt"
        assert trunk.is_file()
        reference=json.loads((base/f"seed{seed}-w128.jsonl").read_text())
        keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
        cfg=reference["config"]
        assert cfg["gckpt"]==str(trunk)
        for cut in (True,False):
            folder=out/f"acq{acq}"/("split" if cut else "continuous")
            folder.mkdir(parents=True,exist_ok=True)
            for window in (128,256):
                tag=f"seed{seed}-w{window}"
                dest=folder/f"{tag}.jsonl"
                if not dest.exists():
                    tmp=dest.with_suffix(".partial")
                    if tmp.exists(): raise RuntimeError(f"Inspect incomplete output {tmp}")
                    cmd=[sys.executable,"-I",str(out/"engine/env/train.py"),"--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",tag,"--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in keys)]
                    env={**os.environ,"M46_WINDOW":str(window),"M46_CUT":str(int(cut)),"M46_STARTS":str(out/"starts"/f"{seed}.npy")}
                    with dest.with_suffix(".log").open("w") as log:
                        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    r=json.loads(tmp.read_text())
                    assert len(r["probes"])==17 and r["probes"]["0"]==reference["probes"]["0"]
                    tmp.replace(dest)
                r=json.loads(dest.read_text())
                assert (r["training_span"],r["training_rows"],r["window"],r["midpoint_cut"])==(512,8,window,cut)
                assert r["config"]==cfg and r["probes"]["0"]==reference["probes"]["0"]
                if batch is None: batch=r["phase2_hash"]
                assert batch==r["phase2_hash"]
        print(f"seed {seed}, acquisition {acq} complete",flush=True)
