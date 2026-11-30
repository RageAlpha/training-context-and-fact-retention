"""Recompute fed-input digests from corpus bytes; verify first-step disjoint-block geometry."""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

from analyze import job, OUT, write_csv

def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    manifests=[]; feed_cache={}; code=[]
    for width,seed in job.DEV+job.TEST:
        pool, starts, control=job.inputs(width,seed)
        key=(pool,starts)
        if key not in feed_cache:
            corpus=np.memmap(pool/"train.bin", np.uint16,"r")
            tokens=hashlib.sha256(); fed=hashlib.sha256()
            table=np.load(starts)
            assert table.shape==(128,8)
            for offsets in table:
                xy=corpus[offsets[:,None]+np.arange(513)].astype(np.int64)
                assert xy.shape==(8,513) and not np.any(xy==0)
                tokens.update(xy.tobytes())
                fed.update(xy[:,:-1].tobytes()); fed.update(xy[:,1:].tobytes())
            feed_cache[key]=(tokens.hexdigest(),fed.hexdigest())
        tok,fed=feed_cache[key]
        records={a:job.load(job.path(width,seed,a)) for a in job.ARMS}
        base=records["none"]
        for r in records.values():
            assert r["phase2_hash"]==tok and r["fed_sha256"]==fed
            assert r["finished"]>r["started"] and len(r["probes"])==17
            assert r["window"]==128 and r["midpoint_cut"] and r["omit"]=="none" and r["route"]=="plain"
            assert r["probes"]["0"]==control["probes"]["0"]
            assert len(r["web_curve"])==17 and r["web_sha256"]==base["web_sha256"]
        for arm in ("qk","qv","kv","qkv"):
            singles=[records[a]["swap_norms"][0] for a in arm]
            np.testing.assert_allclose(np.linalg.norm(singles),records[arm]["swap_norms"][0],rtol=2e-5)
        manifests.append(dict(width=width,seed=seed,params=base["params"],initial_correct=base["probes"]["0"]["per_fact_ok"].count("1"),
                              words_per_step=4096,steps=128,checkpoint=control["config"]["gckpt"],
                              checkpoint_sha256=sha_file(Path(control["config"]["gckpt"])),corpus=str(pool),
                              schedule=str(starts),schedule_sha256=sha_file(starts),source_tokens_sha256=tok,
                              fed_sha256=fed,web_eval_sha256=base["web_sha256"]))
    write_csv(OUT/"data-manifest.csv",manifests)
    repo=OUT.parents[2]
    source=[Path(job.train.__file__),Path(job.train.__file__).with_name("model.py"),
            Path(job.train.__file__).with_name("opt.py"),Path(job.train.__file__).with_name("facts.py"),
            job.TOP/"cumulative-first-layer-swap/run_trial.py",job.TOP/"first-layer-update-swap/experiment.py",
            job.TOP/"width384-first4/run.py",job.TOP/"residual-positions/stats.py",repo/"fit/prereg.py",repo/"fit/laws.py"]
    for p in source: code.append(dict(file=str(p.relative_to(repo)),sha256=sha_file(p)))
    import torch
    (OUT/"provenance.json").write_text(json.dumps(dict(git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
        python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        code=code,pools=[dict(path=str(p),train_sha256=sha_file(p/"train.bin"),val_sha256=sha_file(p/"val.bin"),
        tokenizer_sha256=sha_file(p/"tokenizer.json")) for p in sorted({p for p,_ in feed_cache})]),indent=2)+"\n")
    print(f"Audited {len(manifests)} checkpoints and {len(feed_cache)} token schedules.")

if __name__=="__main__": main()
