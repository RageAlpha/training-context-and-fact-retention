import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

import numpy as np
from scipy.stats import t

from run import BASE, OUT, REFERENCE

SEEDS=range(501,509)
ACQS=(64,256)
MODES=("split","continuous","foreign","early","late")
LABEL={"split":"完全隔断","continuous":"真实前文","foreign":"其他文档前文","early":"仅前 8 个位置直接跨界","late":"仅前 8 个位置禁止直接跨界"}

def interval(values,level=.95):
    m=mean(values)
    half=float(t.ppf((1+level)/2,len(values)-1))*stdev(values)/sqrt(len(values))
    return [m,m-half,m+half]

def fmt(values,level=.95):
    m,lo,hi=interval(values,level)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"

def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def scores(raw):
    probes=raw["probes"]
    assert set(probes)=={str(step) for step in range(0,129,8)}
    ix=[i for i,v in enumerate(probes["0"]["per_fact_ok"]) if v=="1"]
    curve=[]
    for step in range(0,129,8):
        flags=probes[str(step)]["per_fact_ok"]
        curve.append(100*sum(flags[i]=="1" for i in ix)/len(ix))
    return mean((a+b)/2 for a,b in zip(curve,curve[1:])),curve[-1],len(ix)

def compare(values,a,b):
    return [x-y for x,y in zip(values[a],values[b])]

def main():
    corpus=np.memmap(BASE/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
    ends=np.flatnonzero(corpus==0)
    primary={m:[] for m in MODES}
    final={m:[] for m in MODES}
    rows=[]
    with (BASE/"controls.csv").open() as f:
        controls={(int(r["seed"]),int(r["acquisition"])):r for r in csv.DictReader(f)}
    for s in SEEDS:
        starts=np.load(BASE/f"starts/{s}.npy")
        # Reconstruct the feed independently, via row indexing, from the untouched token file.
        foreign=json.loads((OUT/f"runs/foreign/seed{s}-acq64.json").read_text())
        shifts=foreign["shifts"]
        assert len(shifts)==128
        actual={key:hashlib.sha256() for key in ("orig","foreign","base")}
        for sources,shift in zip(starts,shifts):
            rowsel=(np.arange(8)-shift)%8
            doc=np.searchsorted(ends,sources)
            assert np.all(doc!=doc[rowsel]) and np.array_equal(doc,np.searchsorted(ends,sources+512))
            stream=corpus[sources[:,None]+np.arange(513)].astype(np.int64)
            actual["base"].update(stream.tobytes())
            for offset in (0,1):
                tokens=stream[:,offset:512+offset]
                actual["orig"].update(tokens.tobytes())
                rerouted=tokens.copy()
                rerouted[:,:256]=tokens[rowsel,:256]
                actual["foreign"].update(rerouted.tobytes())
        for a in ACQS:
            ref=json.loads((REFERENCE/f"acq{a}/split/seed{s}-w128.jsonl").read_text())
            ctrl=controls[s,a]
            assert hashlib.sha256(Path(ref["config"]["gckpt"]).read_bytes()).hexdigest()==ctrl["trunk_sha256"]
            for m in MODES:
                path=(REFERENCE/f"acq{a}/{m}/seed{s}-w128.jsonl") if m in ("split","continuous") else OUT/f"runs/{m}/seed{s}-acq{a}.json"
                raw=json.loads(path.read_text())
                assert raw["phase2_hash"]==actual["base"].hexdigest()==ctrl["phase2_sha256"]
                assert raw["config"]==ref["config"] and raw["probes"]["0"]==ref["probes"]["0"]
                if m not in ("split","continuous"):
                    assert raw["fed_sha256"]==actual["foreign" if m=="foreign" else "orig"].hexdigest()
                    if m=="foreign": assert raw["shifts"]==shifts
                auc,last,learned=scores(raw)
                assert learned==int(ctrl["learned"])
                rows.append(dict(seed=s,acq=a,mode=m,learned=learned,auc=auc,final=last,web=raw["val_loss"]))
        for m in MODES:
            arms=[r for r in rows if r["mode"]==m and r["seed"]==s]
            primary[m].append(mean(r["auc"] for r in arms))
            final[m].append(mean(r["final"] for r in arms))
    write("arms.csv",rows)
    pairs=[]
    lines=["前文来源与边界位置干预。指标为原本答对的题在阅读期间的平均保留率。",
           "8 个配对种子、每种子两种事实学习起点。中等后续学习率 0.001；窗口 128；128 步；同一批输入目标。","",
           "条件 / 全程平均保留率 / 终点保留率"]
    for m in MODES:
        lines.append(f"{LABEL[m]}　{mean(primary[m]):.2f}%　{mean(final[m]):.2f}%")
    for x,y in (("continuous","split"),("continuous","foreign"),("foreign","split"),("early","split"),("continuous","early"),("late","split"),("continuous","late"),("early","late")):
        d=compare(primary,x,y)
        lines.append(f"{LABEL[x]} 减 {LABEL[y]}（百分点，配对 95% 区间）　{fmt(d)}　正方向 {sum(v>0 for v in d)}/8")
        for s,v in zip(SEEDS,d): pairs.append(dict(seed=s,contrast=f"{x}-{y}",difference=v))
    lines.append("真实减错配的配对 90% 区间（±1 为等效界限）　"+fmt(compare(primary,"continuous","foreign"),.90))
    write("paired.csv",pairs)
    with (OUT/"frozen-prediction.csv").open() as f: frozen=list(csv.DictReader(f))
    assert len(frozen)==3200
    lines+=["","共同初始模型的下一词预测损失（nats/词元，越低越好）。每个检查点 8 个相同批次。后半段开头 8 个查询位置："]
    for m in MODES:
        group=[float(r["nll"]) for r in frozen if r["mode"]==m and int(r["start"])==256]
        lines.append(f"{LABEL[m]}　{mean(group):.4f}")
    lines+=["","已从原语料重建输入和预测目标哈希，并检查每个错配前文与对应后半段具有不同的源文档编号。两个基准的同一检查点重跑逐题和网页损失与旧结果一致。区间按种子配对计算；不同对照各自给出区间。"]
    (OUT/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__": main()
