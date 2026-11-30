import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.stats import t
from corpus import POOL

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
CODES=(0,1,23,123)
SEEDS=range(3901,3909)

def lines(name):
    return [json.loads(s) for s in (OUT/name).read_text().splitlines()]

def check():
    manifest={rel:h for _,h,rel in (s.split() for s in (TOP/"FREEZE.md").read_text().splitlines())}
    for name in ("fit.json","predictions.jsonl","jobs.jsonl","PLAN.md"):
        p=OUT/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[str(p.relative_to(TOP))]
    pred={r["tag"]:r for r in lines("predictions.jsonl")}
    actual={r["tag"]:r for r in lines("results.jsonl")}
    assert len(pred)==len(actual)==32 and pred.keys()==actual.keys()
    provenance=json.loads((POOL/"provenance.json").read_text())
    assert hashlib.sha256((POOL/"train.bin").read_bytes()).hexdigest()==provenance["train_sha256"]
    with (POOL/"documents.csv").open() as f:
        documents=list(csv.DictReader(f))
    assert len(documents)==provenance["distinct"]==len({r["sha256"] for r in documents})
    assert all(12512<=int(r["source_row"])<24512 for r in documents)
    flat=np.memmap(POOL/"train.bin",dtype=np.uint16,mode="r")
    ends=np.flatnonzero(flat==0)
    np.testing.assert_array_equal(ends,[int(r["offset"]) for r in documents])
    fresh=set()
    rows=[]
    for seed in SEEDS:
        starts=np.load(OUT/f"starts/{seed}.npy");assert starts.shape==(128,8)
        docs=set(np.searchsorted(ends,starts.ravel()).tolist())
        assert not (docs & fresh) and min(docs)>0 and max(docs)<=len(documents)
        fresh.update(docs)
        tokens_hash,feed_hash=hashlib.sha256(),hashlib.sha256()
        for batch in starts:
            xy=flat[batch[:,None]+np.arange(513)].astype(np.int64)
            assert not (xy==0).any()
            tokens_hash.update(xy.tobytes());feed_hash.update(xy[:,:-1].tobytes());feed_hash.update(xy[:,1:].tobytes())
        trunk=json.loads((OUT/f"trunks/{seed}.json").read_text())
        probe=trunk["probes"]["0"]
        ix=np.flatnonzero(np.array(list(probe["per_fact_ok"]))=="1")
        assert len(probe["per_fact_ok"])==320 and len(ix)>0
        c=trunk["config"]
        assert (c["seed"],c["fseed"],c["d_model"],c["n_layers"],c["lr"]*c["glrx"])==(seed,seed,320,3,.001)
        assert Path(c["gckpt"])==OUT/f"trunks/{seed}.pt"
        for code in CODES:
            raw=json.loads((OUT/f"{seed}/read{code}.json").read_text())
            tag=f"fresh-read{code}-{seed}"
            assert raw["tag"]==tag and raw["config"]==c and raw["probes"]["0"]==probe
            assert pred[tag]["written"]<float((OUT/f"starts/{seed}.started").read_text())<raw["started"]<raw["finished"]==actual[tag]["finished"]
            assert (raw["phase2_hash"],raw["fed_sha256"])==(tokens_hash.hexdigest(),feed_hash.hexdigest())
            assert (raw["window"],raw["training_span"],raw["training_rows"],raw["device"],raw["omit"],raw["route"])==(128,512,8,"cuda","none","plain")
            opened=[] if code==0 else [int(i) for i in str(code)]
            assert raw["direct_reads"]==opened and raw["audited_calls"]=={str(i):128 for i in (1,2,3)}
            assert raw["cross_edges"]=={str(i):8128 if i in opened else 0 for i in (1,2,3)}
            assert len(raw["max_abs_shift"])==24 and min(raw["max_abs_shift"].values())>0
            p=raw["probes"]
            assert set(p)==set(map(str,range(0,129,8)))
            flags=[p[str(i)]["per_fact_ok"] for i in range(0,129,8)]
            assert all(len(f)==320 and set(f)<={"0","1"} for f in flags)
            counts=[sum(f[i]=="1" for i in ix) for f in flags]
            v=100*(counts[0]+counts[-1]+2*sum(counts[1:-1]))/(32*len(ix))
            np.testing.assert_allclose(v,actual[tag]["retention"],rtol=0,atol=1e-10)
            rows.append(dict(seed=seed,read=code,learned=len(ix),retention=v,predicted=pred[tag]["pred"],web_loss=raw["val_loss"]))
    return rows,len(fresh)

def interval(v,level):
    m=v.mean();h=t.ppf((1+level)/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return m,m-h,m+h
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def report():
    rows,docs=check()
    write("branches.csv",rows)
    a={c:np.array([r["retention"] for r in rows if r["read"]==c]) for c in CODES}
    p={c:np.mean([r["predicted"] for r in rows if r["read"]==c]) for c in CODES}
    g={c:a[c]-a[0] for c in CODES}
    d=a[1]-a[123];u=a[1]-a[23]
    diff,lo,hi=interval(d,.90)
    advantage,lower,upper=interval(u,.95)
    equivalent=bool(lo>-1 and hi<1)
    superior=bool(lower>0)
    labels=("全隔断","只有第一层","只有后两层","三层都可")
    text=["# 第一层直接回看的独立复验","",
          f"新模型起点 3901–3908，共 8 个。各起点重新学习独立生成人物题，再对同一检查点和优化器运行四种读法，共 32 条新分支。继续训练所用 {docs} 个源文档与四个旧取样目录无重叠，8 个新种子之间也无文档重叠。语料仍是同一 FineWeb 分片。","",
          "|可直接跨中点的层|冻结的预测成绩|实际成绩|预测增益|实际增益 [95% 区间]|增益均值误差绝对值|","|---|---:|---:|---:|---:|---:|"]
    for c,label in zip(CODES,labels):
        m,l,h=interval(g[c],.95);forecast=p[c]-p[0];gap=abs(m-forecast)
        text.append(f"|{label}|{p[c]:.2f}|{a[c].mean():.2f}|{forecast:+.2f}|{m:+.2f} [{l:+.2f}, {h:+.2f}]|{gap:.2f}|")
    text+=["",f"仅第一层减全部三层为 {diff:+.2f} 道，90% 配对区间 [{lo:+.2f}, {hi:+.2f}]。±1 道等效标准：{'达到' if equivalent else '未达到'}。",
           f"仅第一层减仅后两层为 {advantage:+.2f} 道，95% 配对区间 [{lower:+.2f}, {upper:+.2f}]，{sum(u>0)}/8 个种子为正。优势标准：{'达到' if superior else '未达到'}。",
           f"按事先约定的两项共同判据，机制复现：{'通过' if equivalent and superior else '未通过'}。未达到等效标准本身不足以断言两种设置存在大于 1 道的真实差距。"]
    if equivalent: text[-1]=text[-1].split("。")[0]+"。"
    y=np.array([r["retention"] for r in rows]);yp=np.array([r["predicted"] for r in rows])
    r2=1-sum((y-yp)**2)/sum((y-y.mean())**2);mae=np.mean(abs(y-yp))
    output=subprocess.check_output([sys.executable,str(TOP.parents[1]/"fit/prereg.py"),"score","--pred",str(OUT/"predictions.jsonl"),"--results",str(OUT/"results.jsonl")],text=True)
    assert re.search(rf"= {re.escape(f'{r2:.4f}')} +MAE {re.escape(f'{mae:.4f}')} +n=32 +pending 0",output)
    (OUT/"score2.txt").write_text(output)
    text+=["",f"按上一轮各条件均值预测绝对成绩，Score 2 为 {r2:.4f} R²，32 条逐分支平均绝对误差 {mae:.2f} 道。训练前已在本地冻结计划和数值预测。区间统计单位为种子。每个读法均训练全部参数；记录的 128 次训练掩码和三个层的跨界位置对数已核对。所有分支均对起点答对题在 17 个时刻的成绩按梯形规则独立复算。"]
    write("paired.csv",[dict(seed=s,**{f"gain_{c}":g[c][i] for c in CODES[1:]},first_minus_all=d[i],first_minus_upper=u[i]) for i,s in enumerate(SEEDS)])
    (OUT/"RESULTS.md").write_text("\n".join(text)+"\n")
    print("\n".join(text))
if __name__=="__main__":report()
