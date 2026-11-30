"""Describe shape uncertainty with seed-clustered resampling and distance holdouts."""
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DIST=np.array([0,8,24,64])
LENGTHS=np.geomspace(.25,256,321)

def fit(kind,y,x):
    if kind=="constant":
        return (y.mean(),0.,np.nan)
    if kind=="two_groups":
        return (y[x!=0].mean(),y[x==0].mean()-y[x!=0].mean(),np.nan)
    basis = 2**(-x/LENGTHS[:,None]) if kind=="exp" else 1/(1+x/LENGTHS[:,None])
    centered=basis-basis.mean(axis=1,keepdims=True)
    amp=(centered*(y-y.mean())).sum(1)/(centered**2).sum(1)
    floor=y.mean()-amp*basis.mean(1)
    loss=((floor[:,None]+amp[:,None]*basis-y)**2).sum(1)
    best=loss.argmin()
    return (floor[best],amp[best],LENGTHS[best])

def predict(kind,coef,x):
    f,a,l=coef
    if kind=="constant":
        return np.full(x.shape,f)
    if kind=="two_groups":
        return f+a*(x==0)
    return f+a*(2**(-x/l) if kind=="exp" else 1/(1+x/l))

def main():
    with (HERE/"paired-results.csv").open() as f:
        rows=list(csv.DictReader(f))
    records={(int(r["seed"]),int(r["offset"])):float(r["hit"]) for r in rows}
    values=np.array([[records[s,d] for d in DIST] for s in range(7301,7309)])
    rng=np.random.default_rng(739922)
    draws=values[rng.integers(8,size=(2000,8))].mean(axis=1)
    lengths=np.array([fit("exp",v,DIST)[2] for v in draws])
    lo,hi=np.percentile(lengths,[2.5,97.5])
    edge=np.mean((lengths==LENGTHS[0])|(lengths==LENGTHS[-1]))
    lines=["# 距离曲线能分辨到什么程度？","",
        "用独立轮的完整正确率收益再次定标。此处报告拟合与留出误差；事前冻结的公式在另一张表中独立计分。距离按每个八词块开始处计算。","",
        "|曲线|远端 F|幅度 A|特征距离 L|留一颗种子的 MAE|留出 d=8 的预测 / 实测|留出 d=24 的预测 / 实测|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    names=dict(constant="常数",two_groups="近处/其余",exp="指数",reciprocal="倒数")
    for kind,label in names.items():
        full=fit(kind,values.mean(0),DIST)
        est=[]
        for i in range(8):
            model=fit(kind,np.delete(values,i,axis=0).mean(0),DIST)
            est.append(np.abs(predict(kind,model,DIST)-values[i]).mean())
        mid=[]
        for d in (8,24):
            mask=DIST!=d
            model=fit(kind,values[:,mask].mean(0),DIST[mask])
            mid.append(f"{predict(kind,model,np.array([d]))[0]:.3f} / {values[:,~mask].mean():.3f}")
        length=f"{full[2]:.2f}" if np.isfinite(full[2]) else "—"
        lines.append(f"|{label}|{full[0]:.3f}|{full[1]:.3f}|{length}|{np.mean(est):.3f}|{mid[0]}|{mid[1]}|")
    lines += ["",f"以种子为单位的 2,000 次 bootstrap，指数半衰距离的 95% 百分位区间为 {lo:.2f}–{hi:.2f} 个位置，{100*edge:.1f}% 的拟合落在搜索边界。这个区间以指数形状为前提。留出 d=8 或 24 时，该距离的八个种子均不参与拟合。只测了四个距离，区间没有计入不同曲线形状、模型和文档来源造成的不确定性。","",
        "[次要分析方案](CURVE-PLAN.md) · [真正前瞻的数值预测](RESULTS.md) · [逐种子数据](paired-results.csv)"]
    (HERE/"CURVES.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
