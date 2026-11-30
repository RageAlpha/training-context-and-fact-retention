from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
s=json.loads((out/"alternatives.json").read_text())
path=Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh=path.exists()
if zh:
    font_manager.fontManager.addfont(str(path))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(path)).get_name()
plt.rcParams["axes.unicode_minus"]=False
def choose(ch,en):
    return ch if zh else en
fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),layout="constrained")
data=s["web-0.08"]["by_rate"]
for window,color,shift in (("short","#176a70",-.08),("long","#bc592f",.08)):
    for i,r in enumerate((.0005,.001,.002)):
        v=data[str(r)][window+"_ret"]
        if v["mean"] is None: continue
        m=v["mean"]
        yerr=[[m-v["ci"][0]],[v["ci"][1]-m]] if v["ci"] else None
        axes[0].errorbar(i+shift,m,yerr=yerr,fmt="o",ms=6,capsize=4,color=color,
                         label=choose("继续用短窗口","Stay short") if i==0 and window=="short" else choose("改用长窗口","Switch to long") if i==0 else None)
axes[0].set(xticks=[0,1,2],xticklabels=[f"{lr}\n(n={data[str(lr)]['gain']['n']}/8)" for lr in (.0005,.001,.002)],ylim=(-3,104))
axes[0].set_title(choose("先用短窗口学事实，长窗口网页考试达标时","Retention at matched full-context score"))
axes[0].set_ylabel(choose("原先答对的题仍能答对（%）","Initially correct facts retained (%)"))
axes[0].set_xlabel(choose("后续学习率","Post-training learning rate"))
axes[0].legend(frameon=False,fontsize=8)
for j,(name,txt) in enumerate((("web",choose("长窗口考试","Full context")),("short_web",choose("短窗口考试","Short context")),("balanced",choose("两种考试平均","Mean of both")),("audit_web",choose("换一批文章","Other passages")))):
    v=s[name+"-0.08"]["overall"]["gain"]
    if v["n"]==0: continue
    m=v["mean"]; ci=v["ci"]
    axes[1].errorbar(m,j,xerr=[[m-ci[0]],[ci[1]-m]] if ci else None,fmt="o",color="#415a89",capsize=3)
axes[1].set_yticks(range(4),[choose("长窗口考试","Full"),choose("短窗口考试","Short"),choose("两种考试平均","Mean"),choose("换一批文章","Other passages")])
axes[1].set_title(choose("换一种方式衡量新文章成绩","Alternative progress measures"))
axes[1].axvline(0,color="#777777",ls="--",lw=.8)
axes[1].set_xlabel(choose("改用长窗口后多保留多少（百分点）","Switch-to-long advantage (pp)"))
names=["web","short_web","balanced","audit_web"]
tags=[choose("长窗口考试","Full"),choose("短窗口考试","Short"),choose("两种考试平均","Mean"),choose("换一批文章","Other passages")]
axes[1].set_yticks(range(4),[f"{tag}  (n={s[name+'-0.08']['overall']['gain']['n']}/8)" for name,tag in zip(names,tags)])
axes[1].invert_yaxis()
for a in axes:
    a.spines[["right","top"]].set_visible(False)
    a.grid(alpha=.17)
fig.suptitle(choose("预设的较早目标：网页损失下降 0.08，全部 48 个分支达标","Earlier target: 0.08 loss improvement, all arms reached"))
fig.savefig(out/"retention.png",dpi=180)
