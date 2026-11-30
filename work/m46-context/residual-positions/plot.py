import argparse
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from stats import OUT, stats

p=argparse.ArgumentParser();p.add_argument("--k",type=int,required=True);k=p.parse_args().k
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
cn=font.exists()
if cn:
    font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(zh,en):return zh if cn else en
def read(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    return {(int(r["seed"]),r["arm"]):float(r["auc"]) for r in rows}
def difference(table,arm,base,seeds):
    return [table[s,arm]-table[s,base] for s in seeds]
def mark(ax,x,v,level):
    m,lo,hi=stats(v,level)
    ax.errorbar(x,m,yerr=[[m-lo],[hi-m]],fmt="o",color="#175c57",capsize=4,lw=1.6)
    return m
a=read(OUT/"discovery/arms.csv");b=read(OUT/f"confirmation/arms-{k}.csv");c=read(OUT/f"full-targets/arms-{k}.csv")
fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),layout="constrained")
ax=axes[0];curve=[]
for i,arm in enumerate(("split-boundary","near-16","near-32","near-64","near-128")):
    curve.append(mark(ax,i,difference(a,"continuous-boundary",arm,range(501,509)),.90))
ax.plot(range(5),curve,color="#317e75",lw=1.1)
ax.set_xticks(range(5),["0","9–16","9–32","9–64","9–128"])
ax.set_title(tr("原有 8 个模型","Discovery: 8 original models"))
ax.set_xlabel(tr("能用前文预测的后半段位置","Suffix targets with access to prefix"))
ax.set_ylabel(tr("连续阅读比干预组多保住的旧题（每百题）","Continuous minus intervention (per 100)"))
ax=axes[1]
for i,(table,left,right) in enumerate(((b,"continuous-boundary",f"near-{k}"),(b,f"far-{k}","split-boundary"),(c,"continuous-none",f"allnear-{k}"),(c,f"allfar-{k}","split-none"))):
    mark(ax,i,difference(table,left,right,range(611,619)),.90)
ax.set_xticks(range(4),[tr("连续−近端\n略过头8","Full−near\nskip 8"),tr("远端−隔断\n略过头8","Far−cut\nskip 8"),tr("连续−近端\n全部目标","Full−near\nall"),tr("远端−隔断\n全部目标","Far−cut\nall")],fontsize=9)
ax.set_title(tr(f"独立训练的 8 个模型（分段点 {k}）",f"8 independent models (cutoff {k})"))
ax.set_ylabel(tr("两种训练条件的保留率差（百分点）","Paired retention difference (pp)"))
for ax in axes:
    ax.axhspan(-1,1,color="#dbe8df",alpha=.68,zorder=-1);ax.axhline(0,color="#777",ls="--",lw=.7)
    ax.spines[["top","right"]].set_visible(False)
fig.supxlabel(tr("竖线为配对 90% 区间，浅绿色为事先约定的每百题 ±1 道范围。","Bars are paired 90% intervals. Shading marks ±1 per 100."),fontsize=10)
fig.savefig(OUT/f"residual-{k}.png",dpi=175)
