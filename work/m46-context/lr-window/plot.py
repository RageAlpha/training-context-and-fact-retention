"""Plot the learning-rate comparison and its replication from seed-level estimates."""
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
fig,ax=plt.subplots(2,2,figsize=(10,6.4),layout="constrained",sharex=True)
times=[0,8,32,64,128]
for col,folder in enumerate((out,out/"replication")):
    s=json.loads((folder/"summary.json").read_text())
    for rate,color in ((.0005,"#146858"),(.001,"#435b96"),(.002,"#b44b28")):
        if str(rate) not in s:
            continue
        data=s[str(rate)]
        for i,key in enumerate(("retention_both","window_gain")):
            means=[data[str(t)][key]["mean"] for t in times]
            ax[i,col].plot(times,means,color=color,label=f"{rate:g}",lw=2,marker="o",ms=4)
            if i==1:
                low,high=zip(*(data[str(t)][key]["ci"] for t in times))
                ax[i,col].fill_between(times,low,high,color=color,alpha=.09)
    ax[0,col].set_title((tr("原有 8 个起点","Original eight seeds"),tr("6 个新起点","Six new seeds"))[col])
    ax[0,col].legend(title=tr("后续学习率","Post-training LR"),frameon=False,fontsize=8)
    ax[0,col].set_ylim(-3,104)
    ax[1,col].axhline(0,color="gray",lw=.8,ls="--")
    ax[1,col].set_xlabel(tr("读新文章时的训练步数","Updates on new text"))
for row in ax:
    for a in row:
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",alpha=.16)
        a.set_xticks([0,32,64,96,128])
ax[0,0].set_ylabel(tr("起初答对的事实仍能答对（%）","Initially correct facts retained (%)"))
ax[1,0].set_ylabel(tr("长窗口比短窗口多保留（百分点）","Long minus short (percentage points)"))
low=min(a.get_ylim()[0] for a in ax[1])
high=max(a.get_ylim()[1] for a in ax[1])
for a in ax[1]: a.set_ylim(low,high)
fig.savefig(out/"learning-rate.png",dpi=170)
