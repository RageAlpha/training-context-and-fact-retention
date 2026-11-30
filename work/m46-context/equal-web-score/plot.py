from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=font.exists()
if zh:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(ch,en):
    return ch if zh else en
s=json.loads((out/"summary.json").read_text())
rates=(.0005,.001,.002)
fig,axes=plt.subplots(1,3,figsize=(11.2,4.2),layout="constrained")
primary=json.loads((out/"targets.json").read_text())["primary"]
for ax,(group,k,title) in zip(axes,[
        ("fixed128","retention",tr("读完相同的 128 步","After 128 updates")),
        ("primary","retention",tr("达到相同验证成绩","At matched validation loss")),
        ("primary","step",tr("达标所用的步数","Updates to reach target"))]):
    for w,color,dx in ((64,"#257688",-.075),(256,"#b35029",.075)):
        series=[s[group]["arms"][f"{r}-{w}"][k] for r in rates]
        for i,item in enumerate(series):
            if item["n"]==0: continue
            m=item["mean"]
            ci=item["ci"]
            ax.errorbar([i+dx],[m],yerr=[[m-ci[0]],[ci[1]-m]] if ci else None,
                        fmt="o",color=color,capsize=3,ms=6,label=f"{w} "+tr("词元窗口","tokens") if i==0 else None)
    ax.set_xticks(range(3),[str(r) for r in rates])
    ax.set_xlim(-.35,2.35)
    ax.set_xlabel(tr("后续学习率","Learning rate"))
    ax.set_title(title,fontsize=11)
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    if k=="retention": ax.set_ylim(-3,103)
axes[0].set_ylabel(tr("起初答对的事实仍能答对（%）","Initially correct facts retained (%)"))
axes[2].set_ylabel(tr("训练步数","Updates"))
axes[0].legend(frameon=False,fontsize=8)
fig.suptitle(tr("读同样多的文字，和学到同样好的预测成绩，结果有何不同？","Fixed training budget versus equal validation performance"))
fig.savefig(out/"retention.png",dpi=180)
