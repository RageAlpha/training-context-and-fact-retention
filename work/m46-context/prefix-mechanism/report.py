"""Combine the completed controlled interventions and their stated limits."""
import csv
from pathlib import Path
from statistics import mean

from analyze import fmt, interval

out=Path(__file__).resolve().parent
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

def numbers(rows,key,value):
    return [float(r["difference"]) for r in rows if r[key]==value]

first=read("paired.csv")
second=read("loss-control/paired.csv")
gain=numbers(first,"contrast","continuous-split")
early=numbers(first,"contrast","early-split")
semantic=numbers(first,"contrast","continuous-foreign")
gain_new=numbers(second,"contrast","continuous_minus_split_none")
foreign=numbers(second,"contrast","foreign_minus_split")
foreign_early=numbers(second,"contrast","foreign_early_minus_split")
boundary=numbers(second,"contrast","continuous_minus_split_boundary")
placebo=numbers(second,"contrast","continuous_minus_split_placebo")
interaction=numbers(second,"contrast","omit_boundary_minus_placebo_gap")
assert all(len(x)==8 for x in (gain,early,semantic,gain_new,foreign,foreign_early,boundary,placebo,interaction))
step_report=(out/"update-probe/RESULTS.txt").read_text()
new_doc_report=(out/"loss-control/RESULTS.txt").read_text()
lines=[
    "M46 / S09　把文章从中间隔断后，为什么旧题忘得更多？",
    "",
    "实验问题：读新文章阶段的窗口固定为 128、学习率固定为 0.001。检验前文来源、后半段刚开始时的可见信息、对应位置的下一词训练信号。模型为 1,500,480 参数 GPT。使用人工事实测量旧知识；全程保留率是起点已答对的事实在 128 步内的时间平均。每个配对区间的样本量为 8 个种子。",
    "",
    f"① 前文来源。真实前文相对隔断的平均优势为 {fmt(gain)} 个百分点；真实前文减去另一篇文档的前文为 {fmt(semantic,.90)}（双侧 90% 区间，事先的实际等效界限为 ±1）。前文由本批其他真实文档提供，原来的每个输入词及其下一词目标都保留，错配只改变跨界能看到的文字。其他文档仍可能包含相似主题或共同语言统计。",
    "",
    f"② 位置。每层只让后半段最开始 8 个查询位置直接跨界，其余位置无法直接看上一半，仍带来 {fmt(early)} 个百分点，占完整条件平均优势的 {100*mean(early)/mean(gain):.0f}%（组均值比，非唯一原因分解）。在冻结的共同起点上，真实前文使这些位置更容易预测，错配前文的预测损失则与隔断接近。两种前文的旧题保留接近。中间表示仍可通过后半段内部的注意力继续传播。",
    "",
    f"③ 新文档复验及对训练信号的干预。用此前后续训练未抽到的源文档、原有 8 个获取窗口为 256 的起点再测。正常训练时真前文的优势为 {fmt(gain_new)} 个百分点；用其他文档前文时为 {fmt(foreign)}；只让开头 8 个位置看其他文档前文时为 {fmt(foreign_early)}。对真实/隔断两组均略过分界后头 8 个查询位置的预测损失时，其余目标照常训练，两组之差为 {fmt(boundary)}。略过段内同样多的目标，差为 {fmt(placebo)}。两种删减的配对差为 {fmt(interaction)}。以上区间均为按种子配对的双侧 95% t 区间，各比较单独计算。",
    "",
    "④ 单步回放。同一模型状态复制后读同一批词，实际运行一次 Adam/Muon 更新，再用相同提示测试旧事实。下表使用正确答案的负对数概率，即使正误暂时未变，也能测到更新方向。",
    step_report.strip(),
    "",
    "解释边界：能定位隔断产生额外遗忘的一条训练原因，无法从这些对照推出哪一层或哪组参数存储事实，也不能把人工旧题答错解释为知识被永久删除。新文档是读物复验，未训练新的初始模型。第二阶段是在读到首批结果后设计，其方案在该阶段新训练前写入。",
    "",
    "复现顺序：第一阶段 build.py、run.py、diagnose.py、analyze.py；新文档对照 loss-control/prepare.py、run.py、summarize.py；单步回放 update-probe/prepare.py、run.py、summarize.py；最后运行 plot.py 和 report.py。训练与诊断使用项目原有的 agent-context-use 环境，统计与绘图使用本机基础 Python 环境。每阶段目录内有方案、原始训练结果与配对数据。",
]
(out/"FINDINGS.txt").write_text("\n".join(lines)+"\n")
