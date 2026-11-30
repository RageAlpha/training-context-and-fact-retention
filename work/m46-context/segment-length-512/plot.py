"""Show full-trajectory gain separately for each seed and layout."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
s=json.loads((out/"summary.json").read_text())["overall"]["auc"]
with (out/"paired-effects.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["group"]=="overall"]
path=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=path.exists()
if zh:
    font_manager.fontManager.addfont(str(path))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(path)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(c,e): return c if zh else e
fig,ax=plt.subplots(figsize=(7.1,4.4),layout="constrained")
for r in rows:
    y=[float(r["split_gain"]),float(r["continuous_gain"])]
    ax.plot([0,1],y,lw=.95,color="#a2b0b4",marker="o",ms=3,alpha=.8)
for j,key in enumerate(("split","continuous")):
    v=s[key]; m=v["mean"]; l,h=v["ci95"]
    ax.errorbar(j,m,yerr=[[m-l],[h-m]],fmt="D",ms=7,color="#097568",capsize=5,lw=2,zorder=3)
ax.set_xticks([0,1],[tr("256 处隔断","Cut at 256"),tr("连续读 512","Continuous 512")])
ax.axhline(0,ls="--",c="#666",lw=.9)
ax.set(xlim=(-.36,1.36),ylabel=tr("256 比 128 窗口多保留（百分点）","Average retention gain, 256 vs 128 (pp)"))
ax.set_title(tr("同一篇文字能连续读多长，会改变扩窗的收益吗？","Does the midpoint boundary change the window gain?"))
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=.15)
fig.supxlabel(tr("灰线：同一训练种子。菱形：8 个种子的均值与 95% 配对区间。","Gray lines connect a seed; diamonds are means with paired 95% intervals."),fontsize=9)
fig.savefig(out/"boundary-effect.png",dpi=175)
