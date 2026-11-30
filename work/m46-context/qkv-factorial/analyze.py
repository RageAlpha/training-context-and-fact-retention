"""Fit only development trajectories, then score locally time-stamped predictions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("factorial_runner", OUT/"run.py")
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)
from stats import score, write_csv
sys.path.insert(0, str(OUT.parents[2]/"fit"))
from laws import r2

MODELS = ("constant","count","add","interact")
NONEMPTY = job.ARMS[1:]
def array(rows, key):
    return np.array([r[key] for r in rows])

def features(arm, model):
    q,k,v = (int(part in arm) for part in "qkv")
    if model == "constant": return [1]
    if model == "count": return [q+k+v]
    if model == "add": return [q,k,v]
    return [q,k,v,q*k,q*v,k*v]

def matrix(rows, model):
    return np.array([features(r["arm"], model) for r in rows], dtype=float)

def coefficients(rows, model):
    design = matrix(rows, model)
    assert np.linalg.matrix_rank(design) == design.shape[1]
    return np.linalg.lstsq(design, array(rows,"gain"), rcond=None)[0]

def holdout(rows, model, group):
    predicted = np.full(len(rows), np.nan)
    groups = array(rows,group)
    for value in np.unique(groups):
        train = [r for r in rows if r[group] != value]
        test = [r for r in rows if r[group] == value]
        predicted[groups == value] = matrix(test,model) @ coefficients(train,model)
    return float(r2(array(rows,"gain"),predicted))

def read_rows(cases):
    rows = []
    for width, seed in cases:
        ref = job.load(job.path(width,seed,"none"))
        base, *_ = score(ref)
        for arm in job.ARMS:
            raw = job.load(job.path(width,seed,arm))
            assert all(raw[k] == ref[k] for k in ("config","phase2_hash","fed_sha256","web_sha256"))
            assert raw["arm"] == arm and raw["probes"]["0"] == ref["probes"]["0"]
            auc, end, bits, web, n = score(raw)
            keep = np.array(list(raw["probes"]["0"]["per_fact_ok"])) == "1"
            traj = np.array([100*np.mean((np.array(list(raw["probes"][str(t)]["per_fact_ok"]))=="1")[keep])
                             for t in range(0,129,8)])
            early = float(np.mean((traj[:8]+traj[1:9])/2))
            late = float(np.mean((traj[8:-1]+traj[9:])/2))
            assert abs((early+late)/2-auc) < 1e-8
            rows.append(dict(tag=f"w{width}-s{seed}-{arm}",width=width,seed=seed,arm=arm,gain=auc-base,
                             auc=auc,end=end,bits=bits,early=early,late=late,web=web,learned=n,
                             replay=raw["replay"],started=raw["started"],finished=raw["finished"]))
    return rows

def dump_exclusive(path, contents):
    with path.open("x") as f:
        f.write(contents)

def prepare():
    dest = OUT/"predictions.jsonl"
    if dest.exists():
        assert len(dest.read_text().splitlines())==160
        job.freeze(dest)
        return
    assert not any(job.path(w,s,a).exists() for w,s in job.TEST for a in job.ARMS)
    rows = [r for r in read_rows(job.DEV) if r["arm"] != "none"]
    scores = []
    selected = None
    best = -np.inf
    for model in MODELS:
        a, b = (holdout(rows, model, group) for group in ("seed","arm"))
        value = min(a,b)
        scores.append(dict(model=model,seed_R2=a,arm_R2=b,score1=value))
        if value >= best + .01:
            selected,best = model,value
    fit = {m:coefficients(rows,m).tolist() for m in MODELS}
    data = dict(selected=selected, coefficients=fit, scores=scores)
    fitpath = OUT/"fit.json"
    contents = json.dumps(data,indent=2)+"\n"
    if fitpath.exists(): assert fitpath.read_text()==contents
    else: dump_exclusive(fitpath,contents)
    job.freeze(fitpath)
    digest = hashlib.sha256(fitpath.read_bytes()).hexdigest()
    written = time.time()
    preds = []
    for width, seed in job.TEST:
        for arm in NONEMPTY:
            if width==320 and arm=="qkv": continue
            values = {m:float(np.dot(features(arm,m),fit[m])) for m in MODELS}
            preds.append(dict(tag=f"w{width}-s{seed}-{arm}",width=width,seed=seed,arm=arm,
                              pred=values[selected],models=values,written=written,y="gain",fit_sha=digest))
    assert len(preds)==160
    dump_exclusive(dest,"".join(json.dumps(p)+"\n" for p in preds))
    job.freeze(dest)
    write_csv(OUT/"development-scores.csv",scores)
    print("Prediction file frozen",selected, scores, flush=True)

def stats(values,coverage):
    v=np.array(values)
    mean=float(v.mean())
    half=float(t.ppf((1+coverage)/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    return mean, mean-half, mean+half

def cohorts(rows):
    by=defaultdict(list)
    for r in rows:
        label = "320 开发" if r["seed"]>=3900 else str(r["width"])+" 验证"
        by[label].append(r)
    return by

def summarize():
    predpath = OUT/"predictions.jsonl"
    job.freeze(predpath)
    fit = job.load(OUT/"fit.json")
    selected=fit["selected"]
    predictions = {r["tag"]:r for r in map(json.loads,predpath.read_text().splitlines())}
    rows=read_rows(job.DEV+job.TEST)
    assert len(rows)==256 and sum(r["replay"] for r in rows)==40
    write_csv(OUT/"branches.csv",rows)
    scored=[r for r in rows if r["tag"] in predictions]
    assert len(scored)==160 and all(predictions[r["tag"]]["written"]<r["started"] for r in scored)
    (OUT/"results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in scored))
    performance=[]
    for label,group in {"全部验证":scored,**cohorts(scored)}.items():
        y=array(group,"gain")
        for model in MODELS:
            predicted=np.array([predictions[r["tag"]]["models"][model] for r in group])
            error=y-predicted
            condition=defaultdict(list)
            for r,e in zip(group,error): condition[r["width"],r["arm"]].append(e)
            performance.append(dict(group=label,model=model,n=len(group),R2=r2(y,predicted),
                                    MAE=np.abs(error).mean(),mean_condition_error=np.mean([abs(np.mean(e)) for e in condition.values()])))
    write_csv(OUT/"prospective-scores.csv",performance)
    gains=[]; comparisons=[]
    for label,group in cohorts(rows).items():
        arms={a:sorted([r for r in group if r["arm"]==a],key=lambda x:x["seed"]) for a in job.ARMS}
        def col(arm, metric): return array(arms[arm],metric)
        for a in job.ARMS:
            d=col(a,"gain")
            mean,lo,hi=stats(d,.95)
            line=dict(group=label,arm=a,mean=mean,lo95=lo,hi95=hi,positive=int(sum(d>0)))
            for metric in ("early","late","end","bits","web"):
                line[metric]=np.mean(col(a,metric)-col("none",metric))
            gains.append(line)
        for left,right in itertools.combinations("qkv",2):
            mean,lo,hi=stats(col(left,"gain")-col(right,"gain"),1-.05/3)
            comparisons.append(dict(group=label,kind="rank",contrast=left+"-"+right,mean=mean,lo=lo,hi=hi,
                                    passes=lo>0 or hi<0))
        for a in ("qk","qv","kv","qkv"):
            err=col(a,"gain")-sum(col(x,"gain") for x in a)
            mean,lo,hi=stats(err,.975)
            comparisons.append(dict(group=label,kind="sum",contrast=a,mean=mean,lo=lo,hi=hi,
                                    passes=lo> -1 and hi<1))
    write_csv(OUT/"condition-means.csv",gains)
    write_csv(OUT/"paired-tests.csv",comparisons)
    print("Completed 256 runs, 40 matched historical trajectories and 160 prospective predictions.",flush=True)

if __name__=="__main__":
    action=argparse.ArgumentParser()
    action.add_argument("stage",choices=["prepare","score"])
    if action.parse_args().stage=="prepare": prepare()
    else: summarize()
