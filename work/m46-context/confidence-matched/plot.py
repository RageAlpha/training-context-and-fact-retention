"""Plot the held-out learning curves and the individual training-seed differences."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from statistics import mean

out=Path(__file__).resolve().parent
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
chinese=font.exists()
if chinese:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def label(zh,en):
    return zh if chinese else en

with (out/"fresh/paired-results.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["threshold_centibits"]=="15"]
summary=json.loads((out/"fresh/summary.json").read_text())["15"]
times=[0,8,32,64,128]
fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),width_ratios=(1.18,1),layout="constrained")
for a,color,name in [(64,"#18736a",label("先用短窗口学","Learned with short window")),
                     (256,"#ac502c",label("先用长窗口学","Learned with long window"))]:
    vals=[mean(float(r[f"pct_{a}_256"]) for r in rows if int(r["step"])==s) for s in times]
    axes[0].plot(times,vals,color=color,marker="o",markersize=4.5,lw=2.1,label=name)
axes[0].legend(frameon=False,fontsize=9)
axes[0].set(xlabel=label("学完事实后继续读文章的步数","Updates after learning the facts"),
            ylabel=label("起初答对的题仍能答对（%）","Initially correct facts retained (%)"),
            ylim=(0,104),xticks=[0,32,64,96,128])
seeds=[int(r["seed"]) for r in rows if r["step"]=="128"]
d=summary["per_seed_delta_pp"]
axes[1].axhline(0,color="#626c75",lw=.8)
axes[1].axhline(mean(d),color="#18736a",ls="--",lw=1.1,label=label("八个种子的平均差","Eight-seed mean"))
axes[1].vlines(seeds,0,d,colors="#a7bdbb",lw=2)
axes[1].scatter(seeds,d,color="#18736a",s=35,zorder=3)
axes[1].set(xlabel=label("新训练种子","Held-out training seed"),
            ylabel=label("终点保留率差：先短减先长（百分点）","Retention difference at 128 updates (pp)"),
            xticks=seeds)
axes[1].legend(frameon=False,fontsize=9)
for ax in axes:
    ax.grid(axis="y",alpha=.15)
    ax.spines[["top","right"]].set_visible(False)
fig.suptitle(label("同一道题，起初把握接近，后来都用长窗口读相同文章",
                   "Matched initial confidence; both groups then read the same text with a long window"))
fig.savefig(out/"retention.png",dpi=180)
