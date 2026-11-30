from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import torch
from setup import OUT,TOP,TEST,PILOT,WIDTHS,DOSES,paths,job,stream,trunk
from analyze import write_csv

def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    selected=job.load(OUT/"selection.json")["doses"]
    key=OUT/"second-stream/weights.json"
    preds=[json.loads(line) for line in (OUT/"predictions.jsonl").read_text().splitlines()]
    pred_time=max(p["written"] for p in preds)
    stamps={}
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        date,h,rel=line.split()
        if rel.startswith(OUT.name+"/"):
            assert digest(TOP/rel)==h
            stamps[rel]=date
    second_stamp=job.freeze(key)
    manifest=[];basetensors=set()
    for s in [*PILOT,*TEST]:
        for w in WIDTHS:
            cfg=trunk(w,s)["config"]
            ck=Path(cfg["gckpt"])
            basetensors.add(ck)
            manifest.append(dict(seed=s,width=w,params=trunk(w,s)["params"],checkpoint=str(ck),
                                 sha256=digest(ck),feed=stream(s)[0]))
            if s in PILOT:continue
            d=selected[str(w)]
            if d:
                a=torch.load(ck,map_location="cpu",weights_only=False)
                b=torch.load(OUT/f"w{w}-s{s}/r{d}.pt",map_location="cpu",weights_only=False)
                def identical(x,y):
                    if isinstance(x,torch.Tensor):return torch.equal(x,y)
                    if isinstance(x,np.ndarray):return np.array_equal(x,y)
                    if isinstance(x,dict):return x.keys()==y.keys() and all(identical(x[k],y[k]) for k in x)
                    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(identical(i,j) for i,j in zip(x,y))
                    return x==y
                assert all(identical(a[k],b[k]) for k in ("opt","mopt","mt","rng","trng","crng","frng","last","seen"))
                assert any(not torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
            cases={(0,"none"),(0,"v")}|{(d,a) for a in ("none","weight","momentum","v")}
            for dose,arm in cases:
                row=job.load(OUT/f"w{w}-s{s}/d{dose}-{arm}.json")
                assert row["started"]>pred_time and (row["training_span"],row["window"],row["training_rows"])==(512,128,8)
            for arm in ("none","v"):
                r=job.load(OUT/f"second-stream/w{w}-s{s}-d{d}-{arm}.json")
                assert r["started"]>second_stamp and len(r["probes"])==17
            for arm in ("h1","h8","natural"):
                r=job.load(OUT/f"momentum-lifetime/w{w}-s{s}-d{d}-{arm}.json")
                assert r["started"]>job.freeze(OUT/"lifetime.py")
                assert len(r["swap_norms"])==128 and r["config"]["mom"]==.95
                assert r["fed_sha256"]==job.load(OUT/f"second-stream/w{w}-s{s}-d{d}-none.json")["fed_sha256"]
            for arm in ("none","v"):
                r=job.load(OUT/f"third-stream/w{w}-s{s}-d{d}-{arm}.json")
                assert r["started"]>job.freeze(OUT/"third-stream/weights.json")
                assert r["fed_sha256"]!=job.load(OUT/f"second-stream/w{w}-s{s}-d{d}-none.json")["fed_sha256"]
    for name,pool in (("second-stream",TOP/"residual-positions/engine/data/fineweb_v1024"),
                      ("third-stream",OUT/"third-stream/reading-corpus")):
        data=np.memmap(pool/"train.bin",np.uint16,"r")
        ends=np.flatnonzero(data==0)
        used=set()
        for seed in TEST:
            schedule=np.load(OUT/name/f"starts-{seed}.npy")
            doc=np.searchsorted(ends,schedule)
            assert np.array_equal(doc,np.searchsorted(ends,schedule+512))
            docs=set(doc.ravel())
            assert not (docs & used);used.update(docs)
            fed=hashlib.sha256()
            for offsets in schedule:
                xy=data[offsets[:,None]+np.arange(513)].astype(np.int64)
                assert not (xy==0).any()
                fed.update(xy[:,:-1].tobytes());fed.update(xy[:,1:].tobytes())
            for w in WIDTHS:
                d=selected[str(w)]
                assert job.load(OUT/name/f"w{w}-s{seed}-d{d}-v.json")["fed_sha256"]==fed.hexdigest()
    write_csv(OUT/"manifest.csv",manifest)
    nmain=len(list(OUT.glob("w*-s51*/d*.json")))
    npilot=len(list(OUT.glob("w*-s6*/d*.json")))
    nsecond=len(list((OUT/"second-stream").glob("w*-s*-d*-*.json")))
    nlifetime=len(list((OUT/"momentum-lifetime").glob("w*-s*-d*-*.json")))
    nthird=len(list((OUT/"third-stream").glob("w*-*.json")))
    assert (npilot,nmain,nsecond,nlifetime,nthird)==(40,120,48,72,48)
    assert len(list(OUT.glob("w*-s51*/trunk.pt")))==24
    files=[OUT/"RESULTS.md",OUT/"COMPONENTS.md",OUT/"second-stream/RESULTS.md",OUT/"SUMMARY.md"]
    assert all(p.stat().st_size>0 for p in files)
    (OUT/"verified.json").write_text(json.dumps(dict(pilot=npilot,first_stream=nmain,second_stream=nsecond,
        lifetime=nlifetime,third_stream=nthird,new_trunks=24,paired_test_seeds=12,frozen_files=stamps,gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,cuda=torch.version.cuda),indent=2)+"\n")

if __name__=="__main__":main()
