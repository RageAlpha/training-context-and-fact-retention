from pathlib import Path
import csv
import numpy as np
from analysis_results import show,interval

OUT=Path(__file__).resolve().parent

def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def values(rows,key,**filters):
    return np.array([float(r[key]) for r in rows if all(r[k]==str(v) for k,v in filters.items())])

def main():
    components=read("optimizer-interventions.csv")
    life=read("momentum-lifetime/results.csv")
    final=read("third-stream/paired-results.csv")
    final_model=read("third-stream/model-results.csv")
    sel={w:{arm:values(life,"gain",width=w,arm=arm,scheme="balanced") for arm in ("h1","h8","natural")} for w in (320,384)}
    paired=lambda k:values(final,k,scheme="balanced")
    ci=lambda k:interval(paired(k),.90)
    ess=min(float(r["ess"])/int(r["n"]) for r in final if r["scheme"]=="balanced")
    matched=ci("conf")[1]>-4 and ci("conf")[2]<4 and ci("control")[1]>-3 and ci("control")[2]<3 and ess>=.5-1e-10
    gap=interval(paired("gain"),.95)
    lines=["# 为什么参考前文能多保住旧题","",
        "**找到的一条因果机制是第一层 V 的优化器动量。** Muon 把近期梯度保存在动量缓冲区，并让它参与以后几次权重更新。我们让两份模型读相同的网页，每一步从同一状态算出隔断和回看两种候选。只拿回看候选的当步 V 权重，或只拿它的 V 动量，其余一律取隔断候选。第一套网页给出下面的结果。","",
        "|第一层 V 采用回看信息的部分|宽 320|宽 384|","|---|---:|---:|"]
    for arm,name in (("weight","只换当步权重"),("momentum","只换动量"),("joint","权重与动量都换")):
        lines.append("|"+name+"|"+"|".join(f"{values(components,arm,width=w).mean():+.2f}" for w in (320,384))+"|")
    lines+=["","单位是每百道起初会的旧题，在读网页期间相对完全隔断平均多答对几道。只换动量时，320 与 384 的差为 "+show(values(components,"momentum",width=320)-values(components,"momentum",width=384))+" 道；二者都换时宽度差为 "+show(values(components,"joint",width=320)-values(components,"joint",width=384))+" 道。改变当步权重的来源单独产生的收益较小。这一对照定位的是训练过程中跨步传递的路径，不能定位旧事实的存储位置。[逐种子干预结果](COMPONENTS.md)","",
        "## 直接控制这个方向保留多久","",
        "用第二套网页的同一批模型，强制每次从回看得到的 V 动量差只在后续 1 步、8 步内直接生效，再与优化器的自然衰减比较。在所有条件下，每一步都取隔断候选的当步权重。此前累积到模型权重的间接作用继续保留。","",
        "|宽度|1 步|8 步|自然衰减|自然减 1 步 [97.5% 区间]|","|---:|---:|---:|---:|---:|"]
    for w,z in sel.items():
        lines.append("|"+str(w)+"|"+"|".join(f"{z[a].mean():+.2f}" for a in ("h1","h8","natural"))+"|"+show(z["natural"]-z["h1"],.975)+"|")
    one_gap=sel[320]["h1"]-sel[384]["h1"]
    natural_gap=sel[320]["natural"]-sel[384]["natural"]
    lines.extend(["","在同一套文章和题上，若只让动量差影响下一次更新，两种宽度的增益差为 "+show(one_gap)+" 道；按自然衰减延续时为 "+show(natural_gap)+" 道。两种操作造成的宽度差变化为 "+show(natural_gap-one_gap)+" 道。这项干预直接显示，延续数步的 V 动量是该设置下放大宽度差的一条途径。"])
    passed=[str(w) for w,z in sel.items() if interval(z["natural"]-z["h1"],.975)[1]>0]
    lines+=["","自然衰减相对仅保留一步的预设区间检验，通过的宽度为 "+("、".join(passed) if passed else "无")+"。8 步与自然衰减能否互换，需要另设等效检验。[保留时间的完整结果](momentum-lifetime/RESULTS.md)","",
        "## 宽模型本来就忘得少，这能解释多少","",
        "直接给宽 320 多复习一次，使它在完全隔断时每百题多答对 1.55 道，但 V 的收益只改变 −0.06 道 [−0.37, +0.25]。只靠复习未能让两宽的遗忘水平相同。第二套文章上的事前题权重仍留下 3.18 道隔断差，超过预设等效界限。[复习对照](RESULTS.md) · [第二套文章](second-stream/RESULTS.md)","",
        "最终用两套隔断数据只估计每题的稳定难度，冻结题权重，再换第三套此前未用于比较的网页。相同题在两个宽度使用相同权重。以下均为宽 320 减 384 的差。","",
        "- 起点正确答案平均概率差为 "+show(paired("conf"),.90)+" 个百分点（90% 区间）。",
        "- 隔断均分差为 "+show(paired("control"),.90)+" 道（90% 区间），预设等效界限为 ±3 道。",
        "- 两个宽度的 V 增益分别为 "+"、".join(f"{values(final_model,'gain',width=w,scheme='balanced').mean():+.2f}" for w in (320,384))+" 道，差为 "+show(paired("gain"))+" 道（95% 区间）。",
        f"- 各种子有效题数最小为原题数的 {ess:.1%}，预设下限为 50%。",""]
    if matched and gap[1]>0:lines.append("两项平均基线已达到预设的接近标准，V 的收益差依然存在。这削弱了“宽模型本来就忘得少，因此才会出现全部收益差”的解释。配平衡量的是有限精度下的组均值，两组仍有少量隔断分差。剩余差异仍可涉及逐题难度分布、注意力头数、前馈维数和训练后形成的表示。")
    elif matched:lines.append("两项平均基线达到预设标准。是否有实质剩余差异要看上述 V 增益差的区间。")
    else:lines.append("第三套也未同时通过事前配平标准。可以确认 V 动量的局部因果作用，但不能据此排除两组原有遗忘水平对宽度差的贡献。")
    lines+=["","三次比较用的是同一批 12 对新模型。第三套更换的是网页文档，并未增加独立模型数。[最终盲测报告](third-stream/RESULTS.md)","",
            "## 范围与复核","",
            "A5000 共完成 40 条校准、120 条第一套独立种子验证、48 条第二套文章验证、72 条动量时间干预、48 条第三套文章盲测，合计 328 条继续训练轨迹，另训练 24 个新起点。每条轨迹固定阅读 128 步、每步 4,096 个目标词元。结果适用于当前两种三层小模型、Muon、合成人物题及 FineWeb-Edu 设置。两种仅用宽度或可遗忘空间的冻结预测在新模型上的 R² 分别为 −0.037、−0.733，本轮没有验证出通用预测公式。","",
            "![单独改变参数或动量的对照与换文章检验](v-retention.png)","",
            "[实验入口与原始数据说明](README.md) · [预设主方案](PLAN.md) · [动量时间干预方案](LIFETIME-PLAN.md) · [第三套文章方案](THIRD-PLAN.md)"]
    (OUT/"SUMMARY.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
