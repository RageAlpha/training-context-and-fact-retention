import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt

root=Path(__file__).resolve().parent
font_manager.fontManager.addfont("/mnt/c/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"]=font_manager.FontProperties(fname="/mnt/c/Windows/Fonts/msyh.ttc").get_name()
with (root/"curves.csv").open() as f:
    rows=list(csv.DictReader(f))
fig,axs=plt.subplots(1,2,figsize=(9.4,3.8),sharey=True,layout="constrained")
colors=("#555960","#007F79","#BD532D")
for ax,cohort,title in zip(axs,("3901","1901"),("第一批 · 8 个模型","第二批 · 8 个模型")):
    for arm,label,color,style in zip(("cut","swap","read"),("隔断前文","只交换第一层更新","第一层可回看"),colors,(":","-","--")):
        steps=list(range(0,129,8))
        scores=[mean(float(r["accuracy"]) for r in rows if r["cohort"]==cohort and r["arm"]==arm and int(r["step"])==s) for s in steps]
        ax.plot(steps,scores,color=color,ls=style,label=label,lw=2.4)
    ax.set_title(title);ax.set_xlabel("读新文章时的训练步数")
    ax.set_xticks([0,32,64,96,128]);ax.grid(axis="y",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
axs[0].set_ylabel("每百道原本会答的题，仍答对几道")
axs[1].legend(loc="lower left",fontsize=9,frameon=False)
fig.savefig(root/"retention.png",dpi=160)
