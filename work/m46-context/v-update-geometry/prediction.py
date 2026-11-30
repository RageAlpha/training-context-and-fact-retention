from pathlib import Path
import json
import sys
import time
import numpy as np
from analyze_geometry import CASES,DIR,SOURCE,WIDTHS,accuracy,interval,read

def gain(case,w):
    s=case["seed"]
    z=np.array(case["weights"]);z/=z.sum()
    return accuracy(read(DIR/f"{s}-{w}-matched.json"),case["ids"],z)-accuracy(read(DIR/f"{s}-{w}-control.json"),case["ids"],z)

def early(case,w):
    probe=read(DIR/"readout"/f"{case['seed']}-{w}-trace.json")
    assert [r["step"] for r in probe[:2]]==[16,32]
    return np.mean([r["probe"]["direct"] for r in probe[:2]])

def freeze(p):
    import hashlib
    from datetime import datetime,timezone
    ledger=DIR.parent/"FREEZE.md"
    key=str(p.relative_to(DIR.parent))
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    found=[line.split() for line in ledger.read_text().splitlines() if line.endswith(" "+key)]
    if found:
        assert len(found)==1 and found[0][1]==digest
    else:
        with ledger.open("a") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} {digest} {key}\n")

def write():
    for f in ("PREDICTION-PLAN.md","prediction.py"):
        freeze(DIR/f)
    dest=DIR/"predictions.json"
    if dest.exists():
        freeze(dest);return
    while not all((DIR/f"{c['seed']}-{w}-matched.json").exists() for c in CASES[:4] for w in WIDTHS) or not all((DIR/"readout"/f"{c['seed']}-{w}-trace.json").exists() for c in CASES for w in WIDTHS):
        time.sleep(3)
    assert not any((DIR/f"{c['seed']}-{w}-matched.log").exists() for c in CASES[4:] for w in WIDTHS)
    x=np.array([early(c,w) for c in CASES[:4] for w in WIDTHS])
    y=np.array([gain(c,w) for c in CASES[:4] for w in WIDTHS])
    k=float(x@y/(x@x))
    rows=[]
    for c in CASES[4:]:
        for i,w in enumerate(WIDTHS):
            xx=early(c,w)
            rows.append(dict(seed=c["seed"],width=w,x=xx,mechanism=k*xx,width_mean=y[i::2].mean(),pooled=y.mean()))
    dest.write_text(json.dumps(dict(written=time.time(),k=k,rows=rows),indent=1))
    freeze(dest)
    print("Frozen 16 predictions",flush=True)

def verify():
    data=read(DIR/"predictions.json")
    y=[]; predictions=[]
    for r in data["rows"]:
        c=next(c for c in CASES if c["seed"]==r["seed"])
        w=r["width"]
        raw=read(DIR/f"{c['seed']}-{w}-matched.json")
        assert raw["started"]>data["written"] and abs(r["x"]-early(c,w))<1e-12
        y.append(gain(c,w));predictions.append([r[k] for k in ("mechanism","width_mean","pooled")])
    y=np.array(y)
    err=np.array(predictions)-y[:,None]
    r2=1-(err**2).sum(0)/((y-y.mean())**2).sum()
    mae=abs(err).mean(0)
    diff=(abs(err[:,0])-abs(err[:,1])).reshape(-1,2).mean(1)
    s=["# 用早期局部效应预测全程保留收益","",f"用 4 对模型拟合，随后在开跑前写入另外 8 对模型的 16 个预测。X 是隔断训练第 16、32 步旧题正确答案对 V 的即时反应（bit）。拟合得到每百题增益预测为 {data['k']:.3f} × X。","",
    "|方法|前瞻 R²|每百题平均绝对误差|","|---|---:|---:|"]
    for i,label in enumerate(("局部效应公式","同宽度训练均值","总体训练均值")):
        s.append(f"|{label}|{r2[i]:.3f}|{mae[i]:.3f}|")
    s+=["",f"公式减同宽度均值的绝对误差，按种子配对为 {interval(diff,places=3)} 道（95%）。模型族、文章与任务均沿用本轮设置。"]
    (DIR/"PREDICTION.md").write_text("\n".join(s)+"\n")
if __name__=="__main__":
    if sys.argv[1]=="freeze":write()
    else:verify()
