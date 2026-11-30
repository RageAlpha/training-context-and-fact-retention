from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import sys

import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
PRIOR=TOP/"prospective-320-first8"
SEEDS=range(1901,1909)
KS=(0,4,8,256)
LABELS={0:"中间隔断",4:"只开放前 4 个位置",8:"只开放前 8 个位置",256:"一直允许回看"}

def load(folder,name):
    return [json.loads(s) for s in (folder/name).read_text().splitlines()]

def interval(values):
    m=float(np.mean(values))
    d=t.ppf(.975,len(values)-1)*np.std(values,ddof=1)/np.sqrt(len(values))
    return m,m-d,m+d

def collect():
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        _,h,path=line.split()
        assert hashlib.sha256((TOP/path).read_bytes()).hexdigest()==h
    predictions={}
    actual={}
    for folder in (PRIOR,OUT):
        predictions.update({r["tag"]:r for r in load(folder,"predictions.jsonl")})
        actual.update({r["tag"]:r for r in load(folder,"results.jsonl")})
    assert len(predictions)==len(actual)==32
    corpus=np.memmap(TOP/"residual-positions/engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
    forecasts={}
    measured={k:[] for k in KS}
    for seed in SEEDS:
        trunk=json.loads((PRIOR/f"trunks/{seed}.json").read_text())
        starts=np.load(PRIOR/f"starts/{seed}.npy")
        assert starts.shape==(128,8)
        h,f=hashlib.sha256(),hashlib.sha256()
        for batch in starts:
            text=corpus[batch[:,None]+np.arange(513)].astype(np.int64)
            assert not (text==0).any()
            h.update(text.tobytes()); f.update(text[:,:-1].tobytes()); f.update(text[:,1:].tobytes())
        for k in KS:
            folder=PRIOR if k in (0,8) else OUT
            tag=f"m46-prospective-w320-s{seed}-k{k}"
            raw=json.loads((folder/f"runs/{tag}.json").read_text())
            assert raw["tag"]==tag and raw["device"]=="cuda" and raw["config"]==trunk["config"]
            assert raw["probes"]["0"]==trunk["probes"]["0"]
            assert (raw["phase2_hash"],raw["fed_sha256"])==(h.hexdigest(),f.hexdigest())
            p=predictions[tag]
            assert p["written"]<raw["started"]<raw["finished"]==actual[tag]["finished"]
            assert forecasts.setdefault(k,p["pred"])==p["pred"]
            probes=raw["probes"]
            assert set(probes)==set(map(str,range(0,129,8)))
            flags=[probes[str(i)]["per_fact_ok"] for i in range(0,129,8)]
            assert all(len(s)==320 and set(s)<={"0","1"} for s in flags)
            ix=[i for i,v in enumerate(flags[0]) if v=="1"]
            counts=[sum(s[i]=="1" for i in ix) for s in flags]
            val=100*(counts[0]+counts[-1]+2*sum(counts[1:-1]))/(32*len(ix))
            np.testing.assert_allclose(val,actual[tag]["retention"],rtol=0,atol=1e-10)
            measured[k].append(val)
    return forecasts,{k:np.array(v) for k,v in measured.items()}

def main():
    p,a=collect()
    A={k:v-a[0] for k,v in a.items()}
    P={k:v-p[0] for k,v in p.items()}
    lines=["# 宽度 320，回看收益的大小与分布","","在同一模型起点与同一批文章上比较四种读法。每种读法重复 8 次。数字为每百道起点已会的题在阅读期间平均还能答对几道。","",
           "|读法|预测成绩|实测成绩|预测比隔断多答对|实测比隔断多答对|","|---|---:|---:|---:|---:|"]
    for k in KS:
        lines.append(f"|{LABELS[k]}|{p[k]:.3f}|{np.mean(a[k]):.3f}|{P[k]:.3f}|{np.mean(A[k]):.3f}|")
    checks={"总收益偏差（实测减预测）":A[256]-P[256]}
    for k in (4,8):
        r=P[k]/P[256]
        scale=r*(A[256]-P[256])
        shape=A[k]-r*A[256]
        np.testing.assert_allclose(scale+shape,A[k]-P[k],atol=1e-10)
        checks[f"前 {k} 总偏差"]=A[k]-P[k]
        checks[f"前 {k} 偏差中由总收益变化解释的部分"]=scale
        checks[f"前 {k} 按预测占比折算后剩余的偏差"]=shape
    checks["从前 4 到前 8 的增益"]=A[8]-A[4]
    checks["从前 8 到连续的增益"]=A[256]-A[8]
    lines+=["","各比较按 8 个种子配对，区间为单项 95% t 区间。","",
            "|比较|平均差|95% 区间|","|---|---:|---:|"]
    for name,v in checks.items():
        m,lo,hi=interval(v)
        lines.append(f"|{name}|{m:+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
    lines+=["","下表的比例为各条件均值之比。","",
            "|读法|预测占总收益|实测占总收益|增益是否猜在 1 道内|","|---|---:|---:|---|"]
    for k in (4,8,256):
        lines.append(f"|{LABELS[k]}|{P[k]/P[256]:.1%}|{A[k].mean()/A[256].mean():.1%}|{'是' if abs(A[k].mean()-P[k])<=1 else '否'}|")
    with (OUT/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["seed",*[f"retention_{k}" for k in KS],*checks])
        for i,s in enumerate(SEEDS): w.writerow([s,*[a[k][i] for k in KS],*[v[i] for v in checks.values()]])
    score=subprocess.check_output([sys.executable,str(TOP.parents[1]/"fit/prereg.py"),"score","--pred",str(OUT/"predictions.jsonl"),"--results",str(OUT/"results.jsonl")],text=True)
    y=np.concatenate([a[4],a[256]])
    resid=np.concatenate([a[4]-p[4],a[256]-p[256]])
    r2=1-sum(resid**2)/sum((y-y.mean())**2)
    mae=np.mean(abs(resid))
    assert re.search(rf"= {re.escape(f'{r2:.4f}')} +MAE {re.escape(f'{mae:.4f}')} +n=16 +pending 0",score)
    (OUT/"score2.txt").write_text(score)
    lines+=["",f"本轮 16 条新增绝对成绩预测的 Score 2 为 {r2:.4f} R²，逐分支平均绝对误差 {mae:.3f} 道。上一轮已知的隔断和前 8 数据仅用于配对比较。所有 32 条记录的输入、目标、起点、评分和冻结时间已核对。两轮均使用本地冻结记录。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    main()
