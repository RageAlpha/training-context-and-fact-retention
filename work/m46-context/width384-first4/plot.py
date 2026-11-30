from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from analyze import ROOT, stats

font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=font.exists()
if zh:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(c,e): return c if zh else e
with (ROOT/"paired.csv").open() as f: rows=[r for r in csv.DictReader(f) if r["scope"]=="自身"]
fig,ax=plt.subplots(figsize=(6.8,4),layout="constrained")
for j,(size,color) in enumerate((("192","#316a88"),("384","#a14b25"))):
    group=[r for r in rows if r["size"]==size]
    for r in group:
        ax.plot([3*j,3*j+1],[float(r["early"]),float(r["total"])],color=color,alpha=.24,lw=1)
    for k,key in enumerate(("early","total")):
        m,lo,hi=stats([float(r[key]) for r in group])
        ax.errorbar(3*j+k,m,yerr=[[m-lo],[hi-m]],fmt="o",ms=8,color=color,capsize=5,lw=2)
ax.axhline(0,color="#888",ls="--",lw=.8)
ax.set_xticks([0,1,3,4],[tr("前4次","First 4"),tr("连续阅读","Continuous")]*2)
ax.set_title(tr("读相同新文章时，回看前文多保住了多少旧题？","How much recall does prefix access save?"))
ax.set_ylabel(tr("相比中间隔断，每100道旧题多答对几道","Additional correct old answers per 100 vs cut"))
ax.set_xlabel(tr("150 万参数                          521 万参数","1.50M parameters                       5.21M parameters"))
ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.16)
fig.supxlabel(tr("细线连接同一种子，点和竖线表示8个种子的均值与95%区间。","Lines pair seeds. Points and bars show means and 95% intervals."),fontsize=9)
fig.savefig(ROOT/"scale-comparison.png",dpi=170)
