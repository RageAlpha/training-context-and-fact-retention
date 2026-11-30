import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
PRIOR=TOP/"cumulative-first-layer-swap"
sys.path.insert(0,str(PRIOR))
from run_trial import run,train,load

def check_plan():
    stamp,digest,_=next(l.split() for l in (TOP/"FREEZE.md").read_text().splitlines() if l.split()[-1]==str((OUT/"PLAN.md").relative_to(TOP)))
    assert digest==hashlib.sha256((OUT/"PLAN.md").read_bytes()).hexdigest()
    return datetime.fromisoformat(stamp).timestamp()

def cohort(start):
    stamp=check_plan()
    rows=[]
    for s in range(start,start+4):
        for arm in ("qkv","o"):
            run(s,arm,output=OUT)
        train._CK.clear()
        ref=load(PRIOR/str(s)/"cut.json")
        ix=np.array([v=="1" for v in ref["probes"]["0"]["per_fact_ok"]])
        for arm in ("cut","qkv","o","swap"):
            new=arm in ("qkv","o")
            r=load((OUT if new else PRIOR)/str(s)/f"{arm}.json")
            assert r["arm"]==arm and r["config"]==ref["config"] and r["probes"]["0"]==ref["probes"]["0"]
            assert all(r[k]==ref[k] for k in ("fed_sha256","phase2_hash","web_sha256"))
            if new:
                assert r["started"]>stamp and len(r["swap_norms"])==128 and min(r["swap_norms"])>0
            assert sorted(map(int,r["probes"]))==list(range(0,129,8))
            series=[100*np.mean((np.array(list(r["probes"][str(i)]["per_fact_ok"]))=="1")[ix]) for i in range(0,129,8)]
            rows.append(dict(seed=s,arm=arm,auc=(sum(series)-(series[0]+series[-1])/2)/16,end=series[-1],web=r["val_loss"]))
        print(f"verified {s}",flush=True)
    return rows

def col(rows,arm,key):
    return np.array([r[key] for r in rows if r["arm"]==arm])

def direction(rows):
    delta=col(rows,"qkv","auc")-col(rows,"o","auc")
    return int(np.sign(delta.mean())) if abs(delta.mean())>=1 and np.all(np.sign(delta)==np.sign(delta.mean())) else 0

def ci(x):
    m=x.mean(); hw=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return f"{m:+.2f} [{m-hw:+.2f}, {m+hw:+.2f}]"

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    groups=[cohort(3901)]
    if direction(groups[0]):
        print("Primary screen threshold met; starting prespecified second cohort.",flush=True)
        groups.append(cohort(1901))
    report=["# 第一层 QKV 和 O 的 128 步更新实验","",
            "每组四个起点、八条新训练分支。各种子复用其已有全隔断和两个投影一起交换的对照。每百道起点已会旧题的全程平均为主指标，单位为道。正差偏向 QKV，区间是按种子配对的 95% t 区间。",""]
    paired=[]
    for rows in groups:
        start=rows[0]["seed"]
        report.extend([f"## {start}–{start+3}","","|取回看更新的部分|全程均分|相对隔断增益 [95% 区间]|第 128 步旧题成绩|最终网页损失|","|---|---:|---:|---:|---:|"])
        for arm in ("cut","qkv","o","swap"):
            a=col(rows,arm,"auc")
            report.append(f"|{dict(cut='无',qkv='QKV',o='O',swap='QKV 和 O')[arm]}|{a.mean():.2f}|{ci(a-col(rows,'cut','auc'))}|{col(rows,arm,'end').mean():.2f}|{col(rows,arm,'web').mean():.5f}|")
        delta=col(rows,"qkv","auc")-col(rows,"o","auc")
        report.extend(["",f"主要比较 QKV 减 O：{ci(delta)} 道。逐种子差依次为 "+", ".join(f"{v:+.2f}" for v in delta)+"。",""])
        for j,x in enumerate(delta):
            paired.append(dict(seed=start+j,qkv_minus_o=x,qkv_gain=col(rows,'qkv','auc')[j]-col(rows,'cut','auc')[j],o_gain=col(rows,'o','auc')[j]-col(rows,'cut','auc')[j]))
    if len(groups)==1:report.append("初筛未达到预设的继续标准，未启动第二批。")
    else:report.append("第二批同方向且达到预设幅度：" + ("是。" if direction(groups[1])==direction(groups[0]) else "否。"))
    report.extend(["","比较选择哪个投影的更新和对应动量取自回看候选，其余张量仍取隔断候选。QKV 合并了查询、键、值三个映射；两种权重的参数量不同。该对照不能定位其中某个映射、单个注意力头，或判断旧事实储存位置。两个组均使用已有的小模型与网页材料。"])
    save("branches.csv",[r for g in groups for r in g]);save("paired.csv",paired)
    (OUT/"RESULTS.md").write_text("\n".join(report)+"\n")
    print("\n".join(report))
if __name__=="__main__": main()
