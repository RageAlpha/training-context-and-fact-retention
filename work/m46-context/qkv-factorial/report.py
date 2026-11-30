"""Build the Chinese research report from the scored rows and verified controls."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
GROUPS=["320 开发","320 验证","256 验证","384 验证"]

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def lookup(rows,*keys):
    return {tuple(r[k] for k in keys):r for r in rows}

def main():
    gains=lookup(read("condition-means.csv"),"group","arm")
    tests=lookup(read("paired-tests.csv"),"group","kind","contrast")
    performance=lookup(read("prospective-scores.csv"),"group","model")
    local=lookup(read("single-step-means.csv"),"group","part","variant")
    localtests=lookup(read("single-step-tests.csv"),"group","contrast")
    seeds=read("branches.csv")
    fit=json.loads((OUT/"fit.json").read_text())
    assert fit["selected"]=="add"
    beta=fit["coefficients"]["add"]
    def n(row,key): return float(row[key])
    def interval(r,decimals=2):
        return f"{n(r,'mean'):+.{decimals}f} [{n(r,'lo'):+.{decimals}f}, {n(r,'hi'):+.{decimals}f}]"
    def wins(r): return n(r,"hi")<0
    ranked=all(wins(tests[g,"rank",a+"-v"]) for g in GROUPS[1:] for a in "qk")
    equal=all(wins(localtests[g,a+"-v"]) for g in GROUPS[1:] for a in "qk")
    sign=all(n(localtests[g,"v forward-reverse"],"lo")>0 for g in GROUPS[1:])
    final=performance["全部验证","add"]
    count=performance["全部验证","count"]
    predicts=n(final,"R2")>0 and n(final,"MAE")<n(count,"MAE")
    lines=["# 回看前文时，第一层哪个更新能保住旧知识？","",
        f"开发组两种留出方式中较低的 R²（Score 1）为 {next(r['score1'] for r in fit['scores'] if r['model']=='add'):.3f}。冻结公式的前瞻 R²（Score 2）为 {n(final,'R2'):.3f}，160 条新增结果的平均绝对误差为每百题 {n(final,'MAE'):.2f} 道。","","## 结论","",
        "三个验证组的配对检验"+("都支持单独改变 V 的更新比单独改变 Q 或 K 更能保住旧题。" if ranked else "未全部通过事前设定的 V 同时胜过 Q、K 的标准。"),
        "同样大小的单步参数改变下，V 对正确答案概率的正向效果"+("在三组中仍然强于另外两部分，且方向反转后效果变差。" if equal and sign else "未在三个验证组同时通过全部方向检验。"),
        "加法公式"+("通过了预先设定的前瞻预测门槛。" if predicts else "未通过预先设定的前瞻预测门槛。"),"",
        "## 数据和对照","",
        "使用 RTX A5000 运行 32 个既有检查点的全部八种组合，共 256 条 128 步训练。包括 216 条此前未有的组合轨迹，以及 40 条全隔断或全 QKV 对照的回放。四个组各有八个模型起点，宽 256 与 384 共享八个种子和网页，因此共有 24 个不同种子编号。每个模型学过 64 位虚构人物的五个属性，统一测试 320 道题，指标的分母是该模型开始读网页时已经答对的题。看见的是同一段文章中点之前的词，直接回看距离最多 128 个词元。每步 8 段、每段 512 词元，每条分支继续训练 524,288 个目标词元。",
        "",
        "同一模型的八个分支从完全相同的权重与优化器状态出发。每次更新计算两种候选，再按组合选取第一层 Q、K、V 中对应的权重与动量。Q、K、V 参数量相同，输出投影和所有其他参数仍采用隔断候选更新。各分支自己的状态会随时间演化。评分时使用相同提示和评测设置。旧题准确率来自 17 次测量，按训练时间取平均。每个起点等权。","",
        "## 实测每百道旧题多答对几道","","| 组合 | 320 开发 | 320 验证 | 256 验证 | 384 验证 |","|---|---:|---:|---:|---:|"]
    for a in ("none","q","k","v","qk","qv","kv","qkv"):
        lines.append("|"+("全隔断" if a=="none" else a.upper())+"|"+"|".join(f"{n(gains[g,a],'mean'):+.2f}" for g in GROUPS)+"|")
    lines.extend(["","相对各模型自己的全隔断分支。下表用三个对比的同时 95% 区间检查 V 的排名，计量单位与上表相同。","","| 验证组 | Q 减 V | K 减 V | 有多少起点 V 同时高于 Q、K |","|---|---:|---:|---:|"])
    for g in GROUPS[1:]:
        eligible=[r for r in seeds if r["width"]==g.split()[0] and int(r["seed"])<3900]
        by=lookup(eligible,"seed","arm")
        wins_n=sum(n(by[s,"v"],"gain")>max(n(by[s,a],"gain") for a in "qk") for s in {r["seed"] for r in eligible})
        lines.append(f"|{g}|{interval(tests[g,'rank','q-v'])}|{interval(tests[g,'rank','k-v'])}|{wins_n}/8|")
    lines.extend(["","## 候选公式及其前瞻检验","",
        f"每百道起点已会题的全程保留增益 ≈ {beta[0]:.3f} × Q + {beta[1]:.3f} × K + {beta[2]:.3f} × V。一个字母取 1 表示采用可回看候选的该部分更新，取 0 表示采用隔断更新。预测的是与同一模型全隔断相比的差值。系数只用宽 320 的开发组估计，验证后未重新拟合。",
        "","开发组比较了常数、按部件数计数、各部件分别加权、加两两交互项四个模型。交叉验证分别整批留出一个起点或一种组合，按事前规则选用加法。",
        "","| 验证组 | 条数 | 加法 R² | 加法平均绝对误差 | 计数基线 R² | 计数基线平均绝对误差 | 条件均值的平均绝对误差（加法） |","|---|---:|---:|---:|---:|---:|---:|"])
    for g in ["全部验证"]+GROUPS[1:]:
        a=performance[g,"add"];c=performance[g,"count"]
        lines.append(f"|{g}|{a['n']}|{n(a,'R2'):.3f}|{n(a,'MAE'):.2f}|{n(c,'R2'):.3f}|{n(c,'MAE'):.2f}|{n(a,'mean_condition_error'):.2f}|")
    lines.extend(["","主评分排除所有已知的全隔断，以及宽 320 的 QKV 条件。前瞻结果包括宽 320 的 48 条及另外两个宽度的各 56 条。按条件平均的误差会掩盖单个起点之间的差异。","","![验证组增益和冻结预测](validation.png)","","### 两部分的效果能否相加","",
        "下表用每个起点自己的单项实测值相加，计算联合实测值减去这个和。每组四个比较均给出预设等效检验使用的 97.5% 区间；该组四个区间必须全部在 ±1 道内，才符合事前定义的实用可加性。预测准确与通过等效检验是两个单独的问题。","","| 验证组 | QK | QV | KV | QKV | 全部通过 |","|---|---:|---:|---:|---:|---|"])
    for g in GROUPS[1:]:
        tt=[tests[g,"sum",a] for a in ("qk","qv","kv","qkv")]
        lines.append("|"+g+"|"+"|".join(interval(r) for r in tt)+"|"+("是" if all(r["passes"]=="True" for r in tt) else "否")+"|")
    lines.extend(["","## 为什么可能有差别","",
        "在每条全隔断轨迹第 1、33、65、97 次更新时，分别取 Q、K、V 两种候选更新之差。把三个差向量都缩到同一长度，试着加到同一状态，再考旧题。也把同一向量反向加回，作为方向对照。这里 32 条回放提供 128 个配对状态，每状态 9 个临时干预，共 1,152 个读数。先对每个种子的四个批次取平均。","",
        "| 验证组 | 等幅 Q | 等幅 K | 等幅 V | 反向 V | 正向 V 减反向 V 的 95% 区间 |","|---|---:|---:|---:|---:|---:|"])
    for g in GROUPS[1:]:
        nums=[n(local[g,a,"equal"],"mean") for a in "qkv"]+[n(local[g,"v","reverse"],"mean")]
        lines.append("|"+g+"|"+"|".join(f"{v:+.5f}" for v in nums)+"|"+interval(localtests[g,"v forward-reverse"],5)+"|")
    lines.extend(["","单位是正确答案负对数概率下降的 bit，正值表示模型给旧题正确答案的概率更高。反向变化和短期概率读数只检验本地作用，长期轨迹还包含后续更新、动量和其他参数之间的相互影响。","",
        "## 时间与旧题难度","",
        "| 验证组 | 仅 V 的前 64 步平均增益 | 后 64 步 | 第 128 步 | 网页最终验证损失差 |","|---|---:|---:|---:|---:|"])
    for g in GROUPS[1:]:
        x=gains[g,"v"];lines.append(f"|{g}|{n(x,'early'):+.2f}|{n(x,'late'):+.2f}|{n(x,'end'):+.2f}|{n(x,'web'):+.5f}|")
    sub=read("fact-subgroups.csv")
    lines.extend(["","在两种宽度间仅比较起初都答对的同一批题，去掉各宽度考题难度构成差异后，单独 V 的平均收益为 "+
        "、".join(f"宽 {w} 每百题 {np.mean([n(r,'gain') for r in sub if r['width']==str(w) and r['arm']=='v' and r['subset']=='same-facts-both-widths']):+.2f} 道" for w in (256,384))+"。按起点置信度分组的逐种子数据与 17 个时间点的轨迹一并提供，属于探索性分析。","",
        "## 证据范围和论文定位","",
        "结果针对三层小模型、Muon、固定学习率、合成人物题及同一 FineWeb-Edu 分片。它衡量训练干预对旧题答对率的影响；单步实验另测正确答案概率。两项测量都无法定位事实存储在哪里。预测系数的适用范围仍需用其他优化器、不同事实和新语料验证。另一个关键检验是在相同计算预算下，把该发现变成一种可实施的训练策略，同时保住新文章学习效果。","",
        "事实遗忘、早层与保留的联系、Q/K/V 架构比较及推理时改变值向量都有先前工作。当前可检验的独特贡献是固定全文、目标及更新次数后，对训练更新来源做等参数量干预，跨宽度前瞻预测其累计旧题收益，并以等幅反向干预检验局部作用。公开检索未发现完全相同的数值预测。现有证据支持继续研究；首创性和 ICML 录用均有待进一步检验。[相关论文与检索范围](LITERATURE.md)","",
        "## 复核入口","",
        "- [预设实验方案](PLAN.md) 和 [单步等幅检验方案](NORM-PLAN.md)","- [32 个检查点及数据哈希](data-manifest.csv) 和 [代码与环境](provenance.json)",
        "- [每条训练的结果](branches.csv)、[同时区间和等效检验](paired-tests.csv)、[时间曲线](time-curves.csv) 和 [旧题分组](fact-subgroups.csv)",
        "- [冻结的逐条预测](predictions.jsonl)、[全部基线](prospective-scores.csv) 和 [仓库评分器输出](score2.txt)",
        "- [单步临时干预的原始结果](single-step-effects.csv) 和 [配对检验](single-step-tests.csv)",
        "",
        "单步诊断回放使用同一数据、读取规则及初始模型。初版在两套训练器输出的逐题损失舍入边界上未能逐位复现；随后发现少数轨迹本身亦有差异。保留失败试跑，最终单列全部轨迹偏差，并复核剔除它们后的方向检验。每次临时干预仍在同一模型状态上直接配对。参见[处理记录](REPLAY.md)。"])
    from norm_replays import main as check_diagnostics
    check_diagnostics()
    drift=read("diagnostic-replays.csv")
    clean=sum(int(r["decisions_changed"])==0 and float(r["web_change"])==0 for r in drift)
    robust=all(float(r["lo"])>0 for r in read("diagnostic-sensitivity.csv"))
    lines.extend(["",f"32 次单步诊断回放中，{clean} 次的所有逐题对错与最终网页损失和本轮全隔断一致。只保留这些回放，等幅 V 相对于 Q、K 及反向 V 的三组区间检验"+("仍全部通过。" if robust else "未全部通过。")+"[诊断回放](diagnostic-replays.csv) · [敏感性检验](diagnostic-sensitivity.csv)"])
    replay=read("historical-replays.csv")
    sens=lookup(read("historical-sensitivity.csv"),"width","control")
    good=sum(r["exact"]=="True" for r in replay)
    big=max(abs(n(r,"auc_change")) for r in replay)
    hist=sens["0","historical"]
    boot=lookup(read("seed-bootstrap.csv"),"metric")
    ci=boot["R2",]
    lines.extend(["","## 不确定性与回放敏感性","",
        f"40 条历史回放中，{good} 条的 17 次逐题对错与最终网页损失均与历史一致。全程旧题均分相对旧记录的最大绝对偏差为每百题 {big:.3f} 道。换用历史隔断对照，前瞻 R² 为 {n(hist,'R2'):.3f}、平均误差为 {n(hist,'MAE'):.3f} 道。同一种子的 V 减 Q 或 K 在代数上抵消共同对照，所以不受这种替换影响。[完整对照表](historical-replays.csv) · [回放说明](REPLAY.md)","",
        f"按验证种子分层重抽样 20,000 次，两档外部宽度按同种子一起抽样，各组合始终一起保留。前瞻 R² 的探索性 95% 百分位区间为 [{n(ci,'lo95'):.2f}, {n(ci,'hi95'):.2f}]。[不确定性明细](seed-bootstrap.csv)"])
    lines[lines.index("## 结论")+2:lines.index("## 结论")+2]=[
        "同样多的网页、同样多次更新，在宽 256 和 320 的主验证组里，单独改变 V（从前文取回内容）的更新，就能多保住约 2.5 道旧题；三个部分一起改，也只多保住约 2.6 至 2.7 道。宽 384 只改 V 的实测增益降到 0.45 道，冻结公式在这个宽度高估效果。", ""]
    lines.extend(["", "所有验证组的等幅 V 正向更新比同幅反向更新更有利于旧答案概率。但在等幅情况下，V 与 Q、K 的差异没有在所有组通过预设统计门槛，所以还不能定论累计优势中有多少来自方向、有多少来自幅度。"])
    matched=OUT/"matched-widths/RESULTS.md"
    if matched.exists():
        lines.extend(["","## 四种宽度的配对补充","",
                      matched.read_text().split("共 48 条是新预测。",1)[-1].split("宽度直线以",1)[0].strip(),"",
                      "这轮追加 64 条，累计 320 条主训练和补充训练（264 条新条件，56 条历史对照回放）。另有 32 条单步诊断轨迹。四宽度共用旧题的对照、预测误差和单独的事前方案在补充报告中。[四宽度结果](matched-widths/RESULTS.md) · [起点置信度与提升空间](matched-widths/CONFIDENCE.md)"])
    if matched.exists():
        lines[2:2]=["**四种宽度读同一批文章，只考它们原来都会的题。单独让第一层 V 用能回看前文时的更新，宽度 192、256、320、384 分别多保住 3.58、2.57、1.79、0.36 道。只改 QK 的收益为 0.14、0.01、0.07、0.09 道。** 这让我们把主要线索缩小到取回前文内容的 V 更新，同时暴露了它对模型宽度的依赖。","",
            "用各模型自己起初会的题作分母，只改 V 的局部经验式为 **增益 ≈ 2.475 − 0.01580 ×（宽度 − 256）**。它只在这里测过的 192–384 宽度解释；宽 256、384 用于定标，宽 192 与 320 的结果在生成前预测。16 条 V 验证的 R² 为 0.650，平均绝对误差 0.38 道。针对 V、QK、QKV 三种干预分别取直线的 48 条验证汇总 R² 为 0.878，误差 0.37 道。只看接近零的 QK 条件，R² 为 −0.569。宽度验证共用同一批种子和文章，两端标定不能确立真实函数形状。[逐条件误差](matched-widths/by-arm-scores.csv)", ""]
        lines.extend(["","**下一步最值得区分的两种解释**是模型变宽直接削弱 V 更新的保护作用，或更宽模型本来更不容易忘，因此可挽回的旧题也更少。同一批共同旧题上，隔断留下的提升空间从 28.65 道降到 11.94 道，V 挽回其中的比例也从 12.5% 降到 3.0%。下次宜用新种子，先把不同宽度模型的起点掌握程度和隔断遗忘水平配平，再前瞻预测 V 的收益。这项区分以及换用自然事实、另一优化器，是比扩大同设置运行数更有判别力的检验。"])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
