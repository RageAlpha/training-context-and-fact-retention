"""Audit matched inputs and independently compute all frozen prediction errors."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def run():
    jobs=read_lines(OUT/"jobs.jsonl")
    preds={r["tag"]:r for r in read_lines(OUT/"predictions.jsonl")}
    observed={r["tag"]:r for r in read_lines(OUT/"results.jsonl")}
    assert len(jobs)==len(preds)==len(observed)==16 and set(preds)==set(observed)=={j["tag"] for j in jobs}
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        _,digest,name=line.split()
        assert hashlib.sha256((TOP/name).read_bytes()).hexdigest()==digest
    corpus=np.memmap(TOP/"residual-positions/engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
    ends=np.flatnonzero(corpus==0)
    seen=set()
    for p in (TOP/"residual-positions/starts").glob("*.npy"):
        seen.update(np.searchsorted(ends,np.load(p).ravel()).tolist())
    doses={0:[],8:[]}
    paired=[]
    for seed in range(1901,1909):
        seq=np.load(OUT/f"starts/{seed}.npy")
        assert seq.shape==(128,8)
        doc_ids=set(np.searchsorted(ends,seq.ravel()).tolist())
        assert not seen.intersection(doc_ids)
        seen.update(doc_ids)
        raw_hash,feed_hash=hashlib.sha256(),hashlib.sha256()
        for starts in seq:
            tokens=corpus[starts[:,None]+np.arange(513)].astype(np.int64)
            assert not (tokens==0).any()
            raw_hash.update(tokens.tobytes())
            feed_hash.update(tokens[:,:-1].tobytes())
            feed_hash.update(tokens[:,1:].tobytes())
        trunk=json.loads((OUT/f"trunks/{seed}.json").read_text())
        cfg=trunk["config"]
        assert (cfg["d_model"],cfg["seed"],cfg["fseed"],cfg["n_layers"],cfg["lr"]*cfg["glrx"])==(320,seed,seed,3,.001)
        for k in (0,8):
            tag=f"m46-prospective-w320-s{seed}-k{k}"
            raw=json.loads((OUT/f"runs/{tag}.json").read_text())
            assert raw["tag"]==tag and raw["config"]==cfg and raw["probes"]["0"]==trunk["probes"]["0"]
            assert (raw["window"],raw["training_rows"],raw["training_span"],raw["omit"],raw["prefix_mode"],raw["midpoint_cut"])==(128,8,512,"none","split",True)
            assert raw["route"]==("near" if k else "plain") and raw["boundary_k"]==8 and raw["device"]=="cuda"
            assert (raw["phase2_hash"],raw["fed_sha256"])==(raw_hash.hexdigest(),feed_hash.hexdigest())
            assert preds[tag]["written"]<raw["started"]<raw["finished"]==observed[tag]["finished"]
            p=raw["probes"]
            assert set(p)==set(map(str,range(0,129,8)))
            flags=[p[str(i)]["per_fact_ok"] for i in range(0,129,8)]
            assert all(len(f)==320 and set(f)<={"0","1"} for f in flags)
            ids=[i for i,v in enumerate(flags[0]) if v=="1"]
            n=np.array([sum(f[i]=="1" for i in ids) for f in flags])
            target=100*(n[0]+n[-1]+2*sum(n[1:-1]))/(32*len(ids))
            np.testing.assert_allclose(target,observed[tag]["retention"],atol=1e-10,rtol=0)
            doses[k].append([preds[tag]["pred"],target])
        forecast=doses[8][-1][0]-doses[0][-1][0]
        gain=doses[8][-1][1]-doses[0][-1][1]
        paired.append(dict(seed=seed,learned=len(ids),predicted_gain=forecast,actual_gain=gain,error=gain-forecast))
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    gain=np.array([r["actual_gain"] for r in paired])
    pred=np.array([r["predicted_gain"] for r in paired])
    margin=t.ppf(.975,len(gain)-1)*np.std(gain,ddof=1)/np.sqrt(len(gain))
    predicted,actual=np.concatenate(list(doses.values())).T
    r2=1-np.sum((predicted-actual)**2)/np.sum((actual-actual.mean())**2)
    mae=np.mean(abs(predicted-actual))
    repo=TOP.parents[1]
    score=subprocess.check_output([sys.executable,str(repo/"fit/prereg.py"),"score","--pred",str(OUT/"predictions.jsonl"),"--results",str(OUT/"results.jsonl")],text=True)
    assert re.search(rf"= {re.escape(f'{r2:.4f}')} +MAE {re.escape(f'{mae:.4f}')} +n=16 +pending 0",score)
    (OUT/"score2.txt").write_text(score)
    lines=["# 宽度 320，前 8 次猜词的事前检验","",
           "| 每百道起点已会的旧题 | 事前预测 | 8 次实测均值 |","|---|---:|---:|"]
    for k,label in ((0,"中间隔断"),(8,"前 8 个位置能跨中点回看")):
        a,b=np.array(doses[k]).mean(axis=0)
        lines.append(f"| {label} | {a:.3f} | {b:.3f} |")
    lines += [f"| 前 8 减隔断 | {pred.mean():.3f} | {gain.mean():.3f} |","",
              f"配对收益的 95% t 区间 [{gain.mean()-margin:.3f}, {gain.mean()+margin:.3f}]。{sum(gain>0)}/8 个种子收益为正。均值预测与实测相差 {abs(gain.mean()-pred.mean()):.3f} 道；逐种子收益的平均绝对误差为 {np.mean(abs(gain-pred)):.3f} 道。始终预测零收益的相应误差为 {np.mean(abs(gain)):.3f} 道。",
              f"按事先约定，区间下限大于 0：{bool(gain.mean()-margin>0)}；均值与预测相差至多 1 道：{bool(abs(gain.mean()-pred.mean())<=1)}。","",
              f"Score 2（16 条绝对保留率预测）R² = {r2:.4f}，逐分支平均绝对误差 {mae:.3f} 道。每个种子有两个配对条件，共 8 个独立重复。只有一个宽度和两种读法。","",
              "冻结文件哈希已复核。8 个新种子的继续训练文档与用于拟合的继续训练文档分离；同种子的两种读法具有相同权重和优化器起点、相同的逐位置输入及目标词元和相同的 17 个测试时刻。公开时间戳未申请。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    run()
