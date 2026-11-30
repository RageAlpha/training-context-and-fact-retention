import hashlib
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from paths import OUT, TOP, NEW, PAIRS, KS, branch, diagonal, read, schedule, trunk, tag

sys.path.insert(0,str(NEW))
from trial import args, score, train

def run(m,d,k,written):
    checkpoint=read(trunk(m))
    original=read(diagonal(d,k))
    cfg=checkpoint["config"]
    assert Path(cfg["gckpt"])==trunk(m).with_suffix(".pt") and Path(cfg["gckpt"]).is_file()
    mode="split" if k==0 else "continuous"
    dest=branch(m,d,k)
    if not dest.exists():
        start=time.time()
        assert start>written
        tmp=dest.with_suffix(".partial")
        assert not tmp.exists()
        os.environ.update(M46_WINDOW="128",M46_CUT=str(int(k==0)),M46_PREFIX=mode,M46_OMIT="none",
                          M46_STARTS=str(schedule(d)),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
        with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
            train.main(args(cfg,tag(m,d,k),tmp))
        raw=read(tmp)
        raw.update(started=start,finished=time.time(),article_seed=d)
        tmp.write_text(json.dumps(raw))
    else:
        tmp=dest
        raw=read(dest)
    assert written<raw["started"]<raw["finished"] and raw["article_seed"]==d and raw["config"]==cfg
    assert raw["probes"]["0"]==checkpoint["probes"]["0"] and raw["tag"]==tag(m,d,k)
    assert (raw["phase2_hash"],raw["fed_sha256"])==(original["phase2_hash"],original["fed_sha256"])
    assert (raw["device"],raw["route"],raw["midpoint_cut"],raw["prefix_mode"],raw["omit"])==("cuda","plain",k==0,mode,"none")
    assert (raw["window"],raw["training_span"],raw["training_rows"])==(128,512,8)
    value=score(raw)[0]
    if tmp!=dest: tmp.replace(dest)
    return dict(tag=tag(m,d,k),model_seed=m,article_seed=d,k=k,retention=value,finished=raw["finished"])

def main():
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        _,digest,path=line.split()
        assert hashlib.sha256((TOP/path).read_bytes()).hexdigest()==digest
    preds={p["tag"]:p for p in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    (OUT/"runs").mkdir(exist_ok=True)
    rows=[]
    for a,b in PAIRS:
        for m,d in ((a,b),(b,a)):
            for k in KS:
                rows.append(run(m,d,k,preds[tag(m,d,k)]["written"]))
            train._CK.clear()
        tmp=OUT/"results.partial"
        tmp.write_text("".join(json.dumps(r)+"\n" for r in rows))
        tmp.replace(OUT/"results.jsonl")
        print(f"{a} and {b} complete",flush=True)
if __name__=="__main__":
    main()
