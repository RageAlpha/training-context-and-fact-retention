import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from tokenizers import Tokenizer
from setup import OUT,TOP,TEST,WIDTHS,job,common,dump
import setup
import experiment_v2 as ex
import paired_stream as ps

DIR=OUT/"third-stream"
POOL=DIR/"reading-corpus"
SOURCE=TOP.parents[1]/"families/llm/testbed-facts-v1/data/fineweb_edu/shard_00000.parquet"
PREVIOUS=OUT/"second-stream"

def prepare_pool():
    sys.path.insert(0,str(TOP/"prep-deps"))
    import pyarrow.parquet as pq
    POOL.mkdir(parents=True,exist_ok=True)
    if (POOL/"provenance.json").exists():return
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=="6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22"
    table=pq.read_table(SOURCE,columns=["text"]).column("text")
    seen=set();docs=[]
    for i in range(36512):
        txt=table[i].as_py();h=hashlib.sha256(txt.encode()).hexdigest()
        if i>=24512 and h not in seen:docs.append((i,h,txt))
        seen.add(h)
    tokenizer=Tokenizer.from_file(str(setup.FRESH/"tokenizer.json"))
    with (POOL/"train.bin").open("wb") as f,(POOL/"documents.csv").open("w") as m:
        writer=csv.writer(m);writer.writerow(["source_row","sha256","offset","tokens"])
        for ix in range(0,len(docs),128):
            batch=docs[ix:ix+128]
            for (row,h,_),enc in zip(batch,tokenizer.encode_batch([d[2] for d in batch])):
                assert 0 not in enc.ids
                writer.writerow((row,h,f.tell()//2,len(enc.ids)))
                f.write(np.array([0,*enc.ids],np.uint16).tobytes())
    for name in ("tokenizer.json","val.bin"):
        if not (POOL/name).exists():(POOL/name).symlink_to((setup.FRESH/name).resolve())
    meta=job.load(setup.FRESH/"meta.json")
    tokens=(POOL/"train.bin").stat().st_size//2
    size=sum(len(txt.encode()) for _,_,txt in docs)
    meta["train"]=dict(tokens=tokens,utf8_bytes=size,bytes_per_token=size/tokens,docs=len(docs))
    dump(POOL/"meta.json",meta)
    dump(POOL/"provenance.json",dict(first=24512,stop=36512,documents=len(docs),tokens=tokens,
         sha256=hashlib.sha256((POOL/"train.bin").read_bytes()).hexdigest()))

def calibration(s,doses):
    ix=common(s); n=len(ix)
    measurements=[]
    for label in ("first","second"):
        ref=[job.load(ps.ORIG_PATH(w,s,doses[str(w)],"none") if label=="first" else PREVIOUS/f"w{w}-s{s}-d{doses[str(w)]}-none.json") for w in WIDTHS]
        measurements.append(ps.baseline(ref[0],ix)-ps.baseline(ref[1],ix))
    a,b=measurements
    cov=np.cov(a,b);r=np.clip(2*cov[0,1]/np.trace(cov),0,1)
    shrink=2*r/(1+r)
    raw=(a+b)/2
    stable=raw.mean()+shrink*(raw-raw.mean())
    x=np.vstack([(ps.probability(ref[0],ix)-ps.probability(ref[1],ix))/4,stable/3])
    A=np.vstack([np.ones(n),x]);target=np.array([n,0,0])
    bound=dict(type="ineq",fun=lambda z:2*n-z@z,jac=lambda z:-2*z)
    ans=minimize(lambda z:(z-1)@(z-1)/2,np.ones(n),jac=lambda z:z-1,
                 method="SLSQP",constraints=[dict(type="eq",fun=lambda z:A@z-target,jac=lambda z:A),bound],
                 bounds=[(0,4)]*n,options=dict(ftol=1e-9,maxiter=500))
    if not ans.success:
        def cost(z):return np.mean((z-1)**2)+1e4*np.sum((x@z/n)**2)
        def grad(z):return 2*(z-1)/n+2e4*x.T@(x@z/n)/n
        ans=minimize(cost,np.ones(n),jac=grad,method="SLSQP",bounds=[(0,4)]*n,
            constraints=[dict(type="eq",fun=lambda z:z.sum()-n,jac=lambda z:np.ones(n)),bound],
            options=dict(ftol=1e-8,maxiter=1000))
    assert ans.success,ans.message
    z=ans.x
    assert min(z)>=-1e-7 and max(z)<=4.000001 and abs(z.sum()-n)<1e-5 and z@z<=2*n+1e-6
    return dict(seed=s,ids=ix.tolist(),weights=z.tolist(),effective=n*n/(z@z),r=r,shrinkage=shrink,
                calibration_residuals=(x@z/n*np.array([4,3])).tolist())

def setup_all():
    for name in ("THIRD-PLAN.md","third.py"):job.freeze(OUT/name)
    ps.DIR=DIR;ps.POOL=POOL
    prepare_pool();ps.make_schedules()
    doses=job.load(OUT/"selection.json")["doses"]
    lock=DIR/"weights.json"
    if not lock.exists():
        assert not any(DIR.glob("w*.json"))
        dump(lock,[calibration(s,doses) for s in TEST])
    return job.freeze(lock)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("prepare","train"));stage=ap.parse_args().stage
    stamp=setup_all()
    if stage=="prepare":return
    doses=job.load(OUT/"selection.json")["doses"]
    ex.paths=ps.new_paths;setup.paths=ps.new_paths;ex.path=ps.new_result
    ex.instrument_margins()
    for s in TEST:
        for w in WIDTHS:
            d=doses[str(w)]
            for a in ("none","v"):
                rr=ex.run(w,s,d,a)
                assert rr["started"]>stamp
                assert rr["fed_sha256"]!=job.load(PREVIOUS/f"w{w}-s{s}-d{d}-none.json")["fed_sha256"]
        print(f"third stream {s} verified",flush=True)
    ps.results()
    report=DIR/"RESULTS.md"
    txt=report.read_text().replace("换一套文章后，考同样且配平的旧题","第三套新文章的最终配平检验").replace(
        "每个种子的题目权重只用第一套网页的隔断结果计算并提前冻结。","每个种子的题目权重用前两套网页的隔断结果、经可靠性收缩后提前冻结。")
    report.write_text(txt)

if __name__=="__main__": main()
