from pathlib import Path
from statistics import mean
import csv
import json
from stats import OUT,delta,stats,show,data_for

k=json.loads((OUT/"discovery/choice.json").read_text())["k"]
arms=("split-none","continuous-none","allnear-8",f"allnear-{k}","allnear-128","allfar-128",
      "split-boundary","continuous-boundary",f"near-{k}",f"far-{k}","near-128","far-128",f"foreign-{k}")
d,rows,docs=data_for("confirmation",arms)
parts=("discovery/RESULTS.txt",f"confirmation/RESULTS-{k}.txt",f"full-targets/RESULTS-{k}.txt",
       f"foreign/RESULTS-{k}.txt","confirmation/RESULTS-128.txt","full-targets/RESULTS-128.txt",
       "precision.txt","step-probe/RESULTS.txt")
assert all((OUT/p).stat().st_size>0 for p in parts)
decisions=[json.loads((OUT/f"{folder}/decision-{w}.json").read_text())
           for w in (k,128) for folder in ("confirmation","full-targets")]
grad=max(r["relative_gradient_error"] for r in json.loads((OUT/"gradient-check.json").read_text()))
with (OUT/"propagation.csv").open() as f:prop=list(csv.DictReader(f))
assert len(prop)==32
ind=float(mean(float(r["far_mean_abs_logit_gap"]) for r in prop))
patch=max(max(float(r["cut_with_continuous_states"]),float(r["continuous_with_cut_states"])) for r in prop)
lines=["M46 / S09　人工分界产生的额外事实遗忘，剩余差距来自哪里？","",
       f"新模型中，所有位置均正常训练，连续读减中间隔断为 {show(delta(d,'continuous-none','split-none'))} 个百分点；两组略过前8个目标后，差为 {show(delta(d,'continuous-boundary','split-boundary'))}。这里和此前的“约3道”均为阅读期间平均保留率差。",
       f"只用连续前文预测第9–{k}个位置、其他保留位置均用隔断条件预测，与完整连续相差 {show(delta(d,'continuous-boundary',f'near-{k}'),.90)}；第9–128个位置得到 {show(delta(d,'continuous-boundary','near-128'),.90)}。均为90%配对区间。新模型和读物独立，先前选择使用的8个种子单独报告。",
       f"所有512个位置正常学习，依次恢复前8、前{k}、前128的前文，保留率从 {mean(v[0] for v in d['split-none']):.2f}% 到 {mean(v[0] for v in d['allnear-8']):.2f}%、{mean(v[0] for v in d[f'allnear-{k}']):.2f}%、{mean(v[0] for v in d['allnear-128']):.2f}%。完整连续为 {mean(v[0] for v in d['continuous-none']):.2f}%。反过来只给128以后的目标前文，相比隔断为 {show(delta(d,'allfar-128','split-none'),.90)} 个百分点。",
       "","实验单位与干预",
       f"发现组为原有 8 个模型，复验组为独立初始化、独立合成事实的 8 个新模型，新读物包含 {docs} 个后续源文档。每模型 3 层、1,500,480 参数，每层窗口 128。后续学习率 0.001，8×512个预测目标，更新128次。略过8的实验仅504个位置产生训练损失。完整预算均为512个位置。每次检验同一批起点已答对的旧题。每8步测一次，主指标为梯形法的全程平均。位置从分界后第1个输入计数，指在该位置预测下一词。",
       "混合条件在同一权重上做两次前向，逐位置选择一种真实下一词损失后只更新一次。某个目标使用前文时，其计算路径中的全部三层都能使用该前文；其余目标按隔断条件预测。它测量的是哪些目标产生的训练更新会改变旧题保留，不等于把上文当成考题提示。相邻干预的差可以按指定顺序相加；不同顺序下边际贡献可能不同。",
       f"从原始词元文件逐批重算输入、目标哈希。前向及自动微分独立核查 504/512 两种预算、四个位置宽度，近端与远端配对梯度恒等式相对误差最大 {grad:.2g}。这个恒等式只用于检查代码。",
       "","作用路径",
       "隔断后，开头位置的训练只能依赖刚累积的一小段上文；往后具有的本段上下文逐步变长。超过局部窗口后，每层都不能直接跨过分界，但前面位置的表示可以把早先的信息传过去。在同一权重上的单步更新与参数分组替换，直接测量这些更新对旧答案概率的影响。详细数据见末节。",
       f"固定模型的32批前向核查：第1层仅后半段前127个位置可能直接受影响；第2层最多扩散至前254个位置；第3层可达段尾。后半段第129个位置及以后输出的平均绝对 logit 差为 {ind:.6f}。互换第2层受影响的表示后，两种方向上与对方远端输出的最大误差均不超过 {patch:.2g}。此为预测值传播的干预，不代表这些远端位置会造成同等大小的事实遗忘。",
       "","判据与边界",
       "发现组在16、32、64、128里选第一个达到事先实用界限的宽度。独立组进行只恢复近端及只恢复远端的互逆测试。精细复验宽度128在发现组结果后、独立组干预结果读取前固定。区间均按训练种子而非题目数计算。±1和±0.25均属于指定精度，不能证明数学意义上差值为零。不能把一个语料、小模型、固定的学习率、训练预算和人造事实上的结论推广成所有遗忘的唯一原因。旧题答错也不能证明知识永久消失。",
       "","数值附录"]
for path in parts:
    lines+=["",path,(OUT/path).read_text().strip()]
lines+=["","复算入口","build.py 与 new_starts.py 准备训练器及采样，trunks.py 生成新检查点和基础对照，run.py、confirm.py、precision.py 执行各条件，子目录 build.py 准备各自对应的训练器。stats.py、original.py、foreign/analyze.py、precision_stats.py 汇总全程和终点。check.py、propagation.py 和 step-probe 下的脚本复核实现及参数路径。plot.py 生成可视化。完整原始结果与每个配置的 logfile 在 discovery/、confirmation/ 和 step-probe/runs/ 中。"]
(OUT/"FINDINGS.txt").write_text("\n".join(lines)+"\n")
