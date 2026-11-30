"""Exploratory transfer of a history-only predictor using a single gradient measurement."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from design import CONTROL, PREVIOUS, measures, read, output_csv
from score_moved import interval

def signal(trace):
    assert trace[0]["step"]==1 and trace[0]["full_norm"]>0
    return trace[0]["chosen_norm"]/trace[0]["full_norm"]

def fit():
    rows=[]
    for s in range(6201,6209):
        for b in (192,256):
            src=HERE.parent/"runs"
            ctrl=read(CONTROL/f"{s}-320-none.json" if b==256 else src/f"{s}-320-b192-d-1.json")
            ids=np.flatnonzero(np.array(list(ctrl["probes"]["0"]["per_fact_ok"]))=="1")
            for d,a in ((0,"front8"),(64,"later8")):
                if b==256:
                    raw=read(PREVIOUS/f"{s}-320-{a}.json")
                    trace=read(PREVIOUS/f"{s}-320-{a}-trace.json")
                else:
                    raw=read(src/f"{s}-320-b192-d{d}.json")
                    trace=raw["trace"]
                gain=(measures(raw,ids,128)-measures(ctrl,ids,128))[0]
                rows.append((d,signal(trace),gain))
    d,x,y=np.array(rows).T
    trained=dict(beta=float(x@y/(x@x)),near=y[d==0].mean(),far=y[d==64].mean(),calibration_rows=len(y))
    path=HERE/"magnitude-fit.json"
    if path.exists():
        assert read(path)==trained
    else:
        path.write_text(json.dumps(trained,indent=2)+"\n")
    return trained

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    pars=fit()
    if args.freeze:
        import run_moved_v2 as engine
        for f in ("magnitude.py","magnitude-fit.json"):
            engine.setup.job.freeze(HERE/f)
        return
    with (HERE/"paired-results.csv").open() as f:
        observed=list(csv.DictReader(f))
    rows=[]
    for obs in observed:
        s,d=int(obs["seed"]),int(obs["offset"])
        raw=read(HERE/"runs"/f"{s}-320-b320-d{d}.json")
        x=signal(raw["trace"])
        n,f=pars["near"],pars["far"]
        rows.append(dict(seed=s,offset=d,signal=x,y=float(obs["hit"]),gradient=pars["beta"]*x,
                         distance=f+(n-f)*2**(-d/8),step=n if d==0 else f))
    output_csv(HERE/"magnitude-scored.csv",rows)
    lines=["# 第一次更新的 V 动量信号能预测遗忘吗？","",
           "探索性比较。只用旧切口 256 和第一轮切口 192 的宽 320、八个历史种子，各自近八与远八的长程收益定标。单步指标 r 为首步选定八次猜词的连读减隔断修正的范数除以所有位置修正的范数，计算时仍使用全批损失分母。分子、分母是向量的长度，因此 r 无须解释为可加占比。",
           f"不含截距的历史拟合得到 G={pars['beta']:.3f}×r。对照为使用相同 32 条校准数据的距离指数以及近远二组。这个诊断是在独立轮已经启动后加入的；它使用的输入来自每组训练的第一批文本，事前的距离预测仍单独计分。","",
           "|八词块起点 d|首步 r（均值）|实测收益（道/百题）|单步预测|同数据定标的距离预测|","|---:|---:|---:|---:|---:|"]
    for d in (0,8,24,64):
        vals=[r for r in rows if r["offset"]==d]
        cols=[np.mean([r[k] for r in vals]) for k in ("signal","y","gradient","distance")]
        lines.append(f"|{d}|{cols[0]:.3f}|{cols[1]:.3f}|{cols[2]:.3f}|{cols[3]:.3f}|")
    y=np.array([r["y"] for r in rows])
    lines+=["","|方法|MAE|R²|","|---|---:|---:|"]
    for k,label in (("gradient","首步幅度"),("distance","距离指数"),("step","近远二组")):
        err=np.array([r[k]-r["y"] for r in rows])
        lines.append(f"|{label}|{abs(err).mean():.3f}|{1-err@err/np.sum((y-y.mean())**2):.3f}|")
    diff=[np.mean([abs(r["gradient"]-r["y"])-abs(r["distance"]-r["y"]) for r in rows if r["seed"]==s])
          for s in range(7301,7309)]
    lines+=["",f"首步幅度预测的 MAE 减去距离预测 MAE 为 {interval(diff)} 道/百题（按种子配对的描述性 95% 区间）。位置与幅度同时变化；此数值比较不能隔离信号的方向、大小或随后各步的因果贡献。","",
            "[逐种子结果](magnitude-scored.csv) · [历史拟合参数](magnitude-fit.json)"]
    (HERE/"MAGNITUDE.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
