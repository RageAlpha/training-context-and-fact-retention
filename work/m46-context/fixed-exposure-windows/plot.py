"""Plot the time-matched measurements and paired differences for the fresh seeds."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from analyze import stats

out=Path(__file__).resolve().parent
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=font.exists()
if zh:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(c,e): return c if zh else e
with (out/"observations.csv").open() as f:
    values={(int(r["seed"]),int(r["acquire"]),int(r["window"]),int(r["step"])):float(r["retention"]) for r in csv.DictReader(f)}
steps=list(range(0,129,8))
seeds=range(501,509)
colors={64:"#475164",128:"#267675",256:"#b65330"}
fig,axes=plt.subplots(1,2,figsize=(10.7,4.0),layout="constrained")
series={}
for w in colors:
    series[w]=[[mean(values[s,a,w,t] for a in (64,256)) for s in seeds] for t in steps]
    axes[0].plot(steps,[mean(v) for v in series[w]],color=colors[w],marker="o",ms=2.8,label=f"{w} "+tr("词元","tokens"))
axes[0].set(ylim=(0,103),ylabel=tr("原先答对的事实仍能答对（%）","Initially correct facts retained (%)"))
for w in (128,256):
    effects=[stats([b-a for a,b in zip(lo,hi)]) for lo,hi in zip(series[64],series[w])]
    axes[1].plot(steps,[x["mean"] for x in effects],color=colors[w],lw=1.8,marker="o",ms=3,label=f"{w} − 64")
    axes[1].fill_between(steps,[x["ci"][0] for x in effects],[x["ci"][1] for x in effects],color=colors[w],alpha=.13)
axes[1].axhline(0,color="#687176",ls="--",lw=.8)
axes[1].set_ylabel(tr("相对 64 窗口多保留（百分点）","Gain over 64-token window (pp)"))
for a in axes:
    a.set_xlabel(tr("学完事实后读新文章的步数","Updates on new text"))
    a.set_xticks([0,32,64,96,128])
    a.legend(frameon=False,fontsize=9)
    a.grid(axis="y",alpha=.17)
    a.spines[["top","right"]].set_visible(False)
fig.suptitle(tr("新文章、阅读量、考试时间相同，只有后续训练窗口不同","Paired forgetting curves at identical text exposures"))
fig.savefig(out/"retention.png",dpi=175)
