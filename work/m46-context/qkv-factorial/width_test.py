"""Prospectively test a width interpolation on the exact same seeds, facts and text."""
import csv
import importlib.util
import itertools
import json
import time

import numpy as np

from analyze import OUT, job, features, r2, stats, write_csv
from subgroups import area, trajectory

spec=importlib.util.spec_from_file_location("width_runner",OUT/"run_v2.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
TOP=job.TOP
ARMS=("none","v","qk","qkv")
WIDTHS=(192,256,320,384)
SEEDS=range(611,619)
DIR=OUT/"matched-widths"
def sources(w,s):
    old=TOP/"residual-positions"
    parent=old/"confirmation" if w==192 else TOP/f"width256-320/{w}/runs"
    return old/"engine/data/fineweb_v1024",old/f"starts/{s}.npy",job.load(parent/f"split-none/{s}.json")

def rows_path(w,s,a):
    return (DIR/"runs" if w in (192,320) else OUT/"runs")/f"w{w}-s{s}"/f"{a}.json"

def predictions():
    dest=DIR/"predictions.jsonl"
    if dest.exists():
        assert len(dest.read_text().splitlines())==48
        return job.freeze(dest)
    assert not any(rows_path(w,s,a).exists() for w in (192,320) for s in SEEDS for a in ARMS)
    with (OUT/"condition-means.csv").open() as f:
        values={(r["group"],r["arm"]):float(r["mean"]) for r in csv.DictReader(f)}
    coefs=job.load(OUT/"fit.json")["coefficients"]["add"]
    lines=[]; written=time.time()
    for w,s,a in itertools.product((192,320),SEEDS,ARMS[1:]):
        lo,hi=(values[f"{x} 验证",a] for x in (256,384))
        linear=lo+(w-256)*(hi-lo)/128
        flat=float(np.dot(features(a,"add"),coefs))
        lines.append(dict(tag=f"w{w}-s{s}-{a}",width=w,seed=s,arm=a,written=written,
                          y="gain",pred=linear,models=dict(original=flat,linear=linear,plateau=lo)))
    with dest.open("x") as f:f.write("".join(json.dumps(r)+"\n" for r in lines))
    return job.freeze(dest)

def evaluate():
    rows=[];changes=[]; replays=[]
    for s in SEEDS:
        originals={w:job.load(rows_path(w,s,"none")) for w in WIDTHS}
        flags={w:np.array(list(o["probes"]["0"]["per_fact_ok"]))=="1" for w,o in originals.items()}
        common=np.flatnonzero(np.logical_and.reduce(list(flags.values())))
        assert len(common)>0 and len({r["fed_sha256"] for r in originals.values()})==1
        assert len({r["phase2_hash"] for r in originals.values()})==1
        for w in WIDTHS:
            base=originals[w]
            if w in (192,320):
                replays.append(dict(width=w,seed=s,changed=base["replay_flips"],web=base["replay_web_difference"]))
            for a in ARMS:
                raw=job.load(rows_path(w,s,a))
                assert raw["config"]==base["config"] and raw["probes"]["0"]==base["probes"]["0"]
                assert raw["fed_sha256"]==base["fed_sha256"]
                for scope,ix in (("own",np.flatnonzero(flags[w])),("common",common)):
                    gain=area(trajectory(raw,ix)-trajectory(base,ix))
                    rows.append(dict(tag=f"w{w}-s{s}-{a}",width=w,seed=s,arm=a,scope=scope,questions=len(ix),
                                     gain=gain,started=raw["started"],finished=raw["finished"]))
    write_csv(DIR/"gains.csv",rows)
    write_csv(DIR/"historical-replays.csv",replays)
    pred={r["tag"]:r for r in map(json.loads,(DIR/"predictions.jsonl").read_text().splitlines())}
    new=[r for r in rows if r["scope"]=="own" and r["tag"] in pred]
    assert len(new)==48 and all(pred[r["tag"]]["written"]<r["started"] for r in new)
    (DIR/"results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in new))
    for w in (0,192,320):
        group=[r for r in new if not w or r["width"]==w]
        y=np.array([r["gain"] for r in group])
        for m in ("original","linear","plateau"):
            e=np.array([pred[r["tag"]]["models"][m] for r in group])-y
            diff=[np.mean([z for r,z in zip(group,e) if (r["width"],r["arm"])==key]) for key in sorted({(r["width"],r["arm"]) for r in group})]
            changes.append(dict(width=w,model=m,n=len(y),R2=r2(y,y+e),MAE=np.abs(e).mean(),mean_condition_error=np.mean(np.abs(diff))))
    write_csv(DIR/"scores.csv",changes)
    groups={}
    for w,scope,a in itertools.product(WIDTHS,("own","common"),ARMS[1:]):
        vals=[r["gain"] for r in rows if (r["width"],r["scope"],r["arm"])==(w,scope,a)]
        groups[w,scope,a]=np.array(vals)
    main=stats(groups[320,"common","v"]-groups[384,"common","v"],.95)
    text=["# 四种宽度，用同一批旧题和新文章比较","",
          "这轮追加 64 条训练。宽 256、384 是已知参照；宽 192、320 的三个激活组合共 48 条是新预测。八个配对种子共享同一批人物题及阅读材料。四宽度都曾答对的题数按种子依次为 "+", ".join(str(r["questions"]) for r in rows if r["width"]==192 and r["scope"]=="common" and r["arm"]=="none")+"。","","| 宽度 | 只 V，自身旧题 | 只 V，共同旧题 | QK，共同旧题 | QKV，共同旧题 |","|---|---:|---:|---:|---:|"]
    for w in WIDTHS:
        txt=[groups[w,scope,a].mean() for scope,a in (("own","v"),("common","v"),("common","qk"),("common","qkv"))]
        text.append("|"+str(w)+"|"+"|".join(f"{x:+.2f}" for x in txt)+"|")
    text.extend(["",f"事前指定的宽 320 减 384 的共同旧题 V 增益为 {main[0]:+.2f} 道，八个配对种子的 95% 区间 [{main[1]:+.2f}, {main[2]:+.2f}]。","",
        "| 验证范围 | 模型 | R² | 平均绝对误差 | 条件均值平均绝对误差 |","|---|---|---:|---:|---:|"])
    names=dict(original="主实验加法",linear="宽度直线",plateau="沿用宽 256")
    for r in changes:
        label=r["width"] or "合并"
        text.append(f"|{label}|{names[r['model']]}|{r['R2']:.3f}|{r['MAE']:.2f}|{r['mean_condition_error']:.2f}|")
    text.append("\n宽度直线以 256、384 的实测均值定标，192 是外推，320 是插值。本轮仍使用同一种人物任务、训练语料来源和优化器。宽度变化同时改变头数、模型容量及已学知识的强弱。")
    (DIR/"RESULTS.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)

if __name__=="__main__":
    DIR.mkdir(exist_ok=True)
    job.freeze(OUT/"WIDTH-PLAN.md");job.freeze(OUT/"width_test.py")
    stamp=predictions()
    runner.inputs=sources;runner.RAW=DIR/"runs"
    for s in SEEDS:
        for w in (192,320):
            for arm in ARMS: runner.run(w,s,arm,stamp)
            runner.train._CK.clear()
            print(f"matched {w=} {s=}",flush=True)
    evaluate()
