"""Show paired window gains in both models, with the practical margin on the second contrast."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
s=json.loads((out/"size-comparison.json").read_text())["own"]
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=font.exists()
if zh:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(ch,en): return ch if zh else en
fig,axes=plt.subplots(1,2,figsize=(9.6,3.3),sharey=True,layout="constrained")
for ax,key,title in zip(axes,("128-64","256-128"),("64 → 128","128 → 256")):
    if key=="256-128": ax.axvspan(-1,1,color="#dbece4",alpha=.72)
    for idx,(sz,color) in enumerate((("754560","#526f83"),("1500480","#a04e28"))):
        v=s[key][sz]
        y=1-idx
        ax.plot(v["ci95"],[y,y],color=color,lw=1.3)
        ax.plot(v["ci90"],[y,y],color=color,lw=4.5,solid_capstyle="butt")
        ax.scatter(v["mean"],y,s=42,color=color,edgecolor="white",linewidth=.6,zorder=3)
    ax.set_title(tr("窗口 ","Window ")+title)
    ax.axvline(0,color="#65686a",ls="--",lw=.8)
    ax.set_ylim(-.56,1.55)
    ax.set_xlabel(tr("全程平均多保留（百分点）","Time-averaged retention gain (pp)"))
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.14)
axes[0].set_yticks([1,0],[tr("75 万参数","0.75M parameters"),tr("150 万参数","1.50M parameters")])
lims=[min(-1.2,min(v["ci95"][0] for k in ("128-64","256-128") for m,v in s[k].items() if m!="large_minus_small")-.22),
      max(1.2,max(v["ci95"][1] for k in ("128-64","256-128") for m,v in s[k].items() if m!="large_minus_small")+.22)]
for ax in axes: ax.set_xlim(*lims)
fig.supxlabel(tr("粗线为 90% 配对区间，细线为 95% 区间。右图底色为事先约定的 ±1 个百分点。","Thick: 90% paired CI. Thin: 95% CI. Shading: pre-specified ±1 pp margin."),fontsize=9)
fig.savefig(out/"window-gains.png",dpi=180)
