"""Plot retention at every scheduled probe using the same axes for all rates."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

out = Path(__file__).resolve().parent
font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
chinese = font.exists()
if chinese:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()

def label(zh, en):
    return zh if chinese else en

data = defaultdict(list)
with (out/"observations.csv").open() as f:
    for r in csv.DictReader(f):
        data[float(r["rate"]), r["layout"], int(r["step"])].append(float(r["retention_pct"]))

fig, axes = plt.subplots(1,3,figsize=(9.4,3.7),sharey=True,layout="constrained")
for ax, rate in zip(axes, (0.0005,0.001,0.002)):
    steps = list(range(0,129,8))
    for layout, name, color, style in (
        ("continuous",label("前文连贯","Continuous"),"#146358","-"),
        ("split",label("中点隔断","Midpoint cut"),"#B04D2A","--"),
    ):
        groups = [data[rate,layout,i] for i in steps]
        assert all(len(g) == 16 for g in groups)
        ax.plot(steps,[mean(g) for g in groups],color=color,ls=style,lw=2,label=name)
    ax.set(title=label("学习率 ","Learning rate ")+str(rate),xticks=[0,32,64,96,128],xlim=(0,128),ylim=(0,102))
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel(label("原先会答的旧题中，仍答对的比例（%）","Initially correct facts still recalled (%)"))
axes[0].legend(frameon=False, loc="lower left")
fig.supxlabel(label("读新文章时的训练步数","Training steps on new text"))
fig.savefig(out/"retention.png",dpi=170)
