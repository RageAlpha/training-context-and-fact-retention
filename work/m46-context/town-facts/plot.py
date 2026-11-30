import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt
from analyze import OUT,ARMS,LABEL,SEEDS,stats
font=Path("/mnt/c/Windows/Fonts/msyh.ttc")
cn=font.exists()
if cn:
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def tr(zh,en):return zh if cn else en
with (OUT/"arm-results.csv").open() as f:
    table={(r["task"],r["arm"],int(r["seed"])):float(r["auc"]) for r in csv.DictReader(f)}
fig,ax=plt.subplots(figsize=(7.8,4.1),layout="constrained")
for t,color,offset,label in (("people","#34669a",-.08,tr("人物资料","People")),("town","#b25621",.08,tr("城镇资料","Towns"))):
    points=[]
    for i,arm in enumerate(ARMS):
        v=[table[t,arm,s]-table[t,ARMS[0],s] for s in SEEDS]
        m,l,h=stats(v); points.append(m)
        ax.errorbar(i+offset,m,yerr=[[m-l],[h-m]],fmt="o",color=color,capsize=3,ms=5)
    ax.plot([i+offset for i in range(len(ARMS))],points,color=color,lw=1.4,label=label)
ax.set_xticks(range(len(ARMS)),LABEL if cn else ["Cut","First 1","First 4","First 8","First 128","Continuous"])
ax.set_ylabel(tr("每 100 道原先会的旧题，相比隔断多保住几道","Additional old facts retained per 100 vs cut"))
ax.set_xlabel(tr("分界后，哪些位置在猜下一个词时能回看前文","Suffix prediction targets with access to the prefix"))
ax.spines[["right","top"]].set_visible(False);ax.grid(axis="y",alpha=.2)
ax.legend(frameon=False)
ax.set_title(tr("阅读同一批新文章时，两类旧知识的保留","Retention of two fact types while reading the same new text"))
fig.text(.99,.005,tr("点为 8 个配对种子的均值，竖线为 95% 区间","Mean of 8 paired seeds; bars show 95% intervals"),ha="right",fontsize=8)
fig.get_layout_engine().set(rect=(0,.045,1,.955))
fig.savefig(OUT/"position-effects.png",dpi=170)
