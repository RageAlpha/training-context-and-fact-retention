import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import hashlib

import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/"prefix-mechanism/loss-control"
WIDTHS=(16,32,64,128)
def stats(vals,level=.95):
    m=mean(vals)
    half=stdev(vals)*float(t.ppf((1+level)/2,len(vals)-1))/sqrt(len(vals))
    return (m,m-half,m+half)
def eq(vals):
    _,lo,hi=stats(vals,.90)
    return lo > -1 and hi < 1
def show(vals,level=.95):
    m,lo,hi=stats(vals,level)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
def delta(data,left,right,metric=0):
    return [a[metric]-b[metric] for a,b in zip(data[left],data[right])]
def score(raw):
    p=raw["probes"]
    times=list(range(0,129,8))
    assert set(p)==set(map(str,times))
    ix=[i for i,v in enumerate(p["0"]["per_fact_ok"]) if v=="1"]
    def curve(metric):
        return [mean((100*(p[str(j)]["per_fact_ok"][i]=="1") if metric=="acc" else p[str(j)]["per_fact_bits"][i]-p["0"]["per_fact_bits"][i]) for i in ix) for j in times]
    acc=curve("acc"); bits=curve("bits")
    def area(x): return mean((a+b)/2 for a,b in zip(x,x[1:]))
    return (area(acc),acc[-1],area(bits),raw["val_loss"],len(ix))
def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def data_for(stage,arms,extra=None):
    discovery=stage=="discovery"
    seeds=range(501,509) if discovery else range(611,619)
    data={arm:[] for arm in arms}
    rows=[]
    corpus=np.memmap(OUT/"engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
    seen_docs=set()
    ends=np.flatnonzero(corpus==0)
    for s in seeds:
        schedule=((OLD if discovery else OUT)/f"starts/{s}.npy")
        starts=np.load(schedule)
        assert starts.shape==(128,8)
        canonical,fed=hashlib.sha256(),hashlib.sha256()
        for batch in starts:
            xy=corpus[batch[:,None]+np.arange(513)].astype(np.int64)
            assert not (xy==0).any()
            seen_docs.update(np.searchsorted(ends,batch).tolist())
            canonical.update(xy.tobytes())
            fed.update(xy[:,:-1].tobytes());fed.update(xy[:,1:].tobytes())
        ref=json.loads(((OLD/f"runs/split-boundary/{s}.json") if discovery else (OUT/f"trunks/{s}.json")).read_text())
        for arm in arms:
            folder=(OLD/"runs") if discovery and arm in ("continuous-boundary","split-boundary","continuous-none","split-none") else OUT/stage
            if extra and arm in extra: folder=extra[arm]
            raw=json.loads((folder/arm/f"{s}.json").read_text())
            assert raw["phase2_hash"]==canonical.hexdigest() and raw["fed_sha256"]==fed.hexdigest()
            assert raw["probes"]["0"]==ref["probes"]["0"] and raw["config"]==ref["config"]
            assert raw["window"]==128 and raw["params"]==1500480 and raw["config"]["lr"]*raw["config"]["glrx"]==.001
            if arm.startswith(("near-","far-")):
                route,k=arm.split("-")
                assert (raw["route"],raw["boundary_k"],raw["omit"])==(route,int(k),"boundary")
            metrics=score(raw)
            data[arm].append(metrics)
            rows.append(dict(seed=s,arm=arm,auc=metrics[0],final=metrics[1],bits_auc=metrics[2],web=metrics[3],learned=metrics[4]))
    excluded=set()
    if not discovery:
        for dir_ in (OLD/"starts",OUT.parent/"segment-length-512/starts"):
            for s in range(501,509):
                excluded.update(np.searchsorted(ends,np.load(dir_/f"{s}.npy").ravel()).tolist())
        assert not (seen_docs & excluded)
    return data,rows,len(seen_docs)

def analyze(stage,k=None):
    discovery=stage=="discovery"
    widths=WIDTHS if discovery else (k,)
    baseline="split-boundary"; full="continuous-boundary"
    arms=[baseline,full,"split-none","continuous-none"]+[f"near-{w}" for w in widths]
    if not discovery: arms.append(f"far-{k}")
    data,rows,docs=data_for(stage,arms)
    directory=OUT/stage
    suffix="" if discovery else f"-{k}"
    write_csv(directory/f"arms{suffix}.csv",rows)
    lines=[f"{stage}，{docs} 个源文档，8 个训练种子。每个位置为一次下一词预测。",
           "条件 / 全程平均旧题保留率 / 第128步保留率 / 全程正确答案增加的比特数"]
    for arm in arms:
        vals=data[arm]
        lines.append(f"{arm}　"+ "　".join(f"{mean(v[i] for v in vals):.3f}" for i in (0,1,2)))
    lines+=["配对差以百分点计，95% t 区间，等效检验用双侧90%区间。"]
    effect=delta(data,full,baseline)
    total=delta(data,"continuous-none","split-none")
    lines.append("正常训练的差距　"+show(total))
    lines.append("两组都略过头8个位置时的差距　"+show(effect))
    pairrows=[]
    def record(name,d,level=.95):
        for s,v in zip(range(501,509) if discovery else range(611,619),d):
            pairrows.append(dict(seed=s,contrast=name,value=v))
        lines.append(name+"　"+show(d,level))
    record("完整差距减略过头8后的差距",[a-b for a,b in zip(total,effect)])
    choices=[]
    for width in widths:
        near=f"near-{width}"
        near_effect=delta(data,near,baseline)
        residual=delta(data,full,near)
        record(f"第9至{width}个位置救回减隔断",near_effect)
        record(f"连续减救回（全程90%）K={width}",residual,.90)
        record(f"连续减救回（终点90%）K={width}",delta(data,full,near,1),.90)
        record(f"连续减救回（旧答案比特90%）K={width}",delta(data,full,near,2),.90)
        if eq(residual) and stats(near_effect)[1]>0: choices.append(width)
    if discovery:
        selected=choices[0] if choices else 128
        (directory/"choice.json").write_text(json.dumps(dict(k=selected,qualifying=choices),indent=2))
    else:
        far=f"far-{k}"
        inverse=delta(data,far,baseline)
        record("只救远端减隔断（全程90%）",inverse,.90)
        record("只救远端减隔断（终点90%）",delta(data,far,baseline,1),.90)
        record("只救远端减隔断（旧答案比特90%）",delta(data,far,baseline,2),.90)
        record("连续减只救远端",delta(data,full,far))
        outcome=dict(width=k,positive=stats(effect)[1]>0,
                     near_equivalent=eq(delta(data,full,near)),far_equivalent=eq(inverse))
        outcome["both_directions"]=all(outcome[key] for key in ("positive","near_equivalent","far_equivalent"))
        lines.append(str(outcome))
        (directory/f"decision-{k}.json").write_text(json.dumps(outcome,indent=2))
    write_csv(directory/f"paired{suffix}.csv",pairrows)
    (directory/f"RESULTS{suffix}.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");p.add_argument("--k",type=int)
    opts=p.parse_args();analyze(opts.stage,opts.k)
