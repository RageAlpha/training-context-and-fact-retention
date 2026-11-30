"""Plot the recall differences between arms, with seed-paired intervals."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from scipy.stats import t

out=Path(__file__).resolve().parent
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
cn=font.exists()
if cn:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(zh,en): return zh if cn else en
def read(path):
    groups=defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f): groups[row["contrast"]].append(float(row["difference"]))
    return groups
panels=[
    (read(out/"paired.csv"),tr("改变可见的前文","Change the accessible prefix"),[
        ("continuous-split",tr("真实前文","True prefix")),
        ("foreign-split",tr("其他文档的前文","Other-document prefix")),
        ("early-split",tr("仅开头 8 个位置可跨界","Only first 8 can look back")),
        ("late-split",tr("仅开头 8 个位置不可跨界","First 8 cannot look back"))]),
    (read(out/"loss-control/paired.csv"),tr("改变参与训练的预测位置","Change the prediction targets"),[
        ("continuous_minus_split_none",tr("用全部目标训练","All targets")),
        ("continuous_minus_split_boundary",tr("去掉分界后前 8 个目标","Exclude first 8 at boundary")),
        ("continuous_minus_split_placebo",tr("去掉段内另外 8 个目标","Exclude 8 elsewhere"))])]
fig,axes=plt.subplots(1,2,figsize=(10.2,3.65),layout="constrained",sharex=True)
for ax,(groups,title,entries) in zip(axes,panels):
    for y,(key,label) in enumerate(entries):
        vals=groups[key]
        assert len(vals)==8
        center=mean(vals)
        half=stdev(vals)*t.ppf(.975,7)/sqrt(8)
        ax.errorbar(center,y,xerr=half,fmt="o",color="#176455",capsize=4,ms=7)
    ax.axvline(0,ls="--",lw=1,color="#888")
    ax.set_yticks(range(len(entries)),[entry[1] for entry in entries])
    ax.set_ylim(len(entries)-.55,-.55)
    ax.set_title(title)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right","left"]].set_visible(False)
fig.supxlabel(tr("相比完全隔断，平均多保住的旧题（每 100 道，含 95% 配对区间）","Additional previously learned facts retained per 100 (paired 95% intervals)"),fontsize=11)
fig.savefig(out/"mechanism.png",dpi=180)
