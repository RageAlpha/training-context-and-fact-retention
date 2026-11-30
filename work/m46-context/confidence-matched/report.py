"""Write a Chinese result sheet from the verified per-seed files."""
import json
from pathlib import Path

out=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text())
prior=read(out/"prior/summary.json")
fresh=read(out/"fresh/summary.json")
audit=read(out/"fresh/audit.json")
margin=read(out/"fresh/margin-check.json")
base=fresh["15"]
def band(metric):
    return f"{metric['mean']:+.2f} [{metric['ci95'][0]:+.2f}, {metric['ci95'][1]:+.2f}]"
def fmt(metric):
    return f"{metric['mean']:.2f}"
mrows=[r for r in margin["seeds"] if r["n_double_matched"]]
d=[r["delta_pp"] for r in mrows]
parts=[
    "M46 / S09　起初同一题都答对、把握相近，先用短窗口学还能多记住吗？",
    "新实验使用 201–208 八个全新种子、约 75 万参数的 GPT、同一个 FineWeb-Edu 分片和 32 个训练分支。每次先用 64 或 256 的窗口学 64 个虚构人物的 320 条事实，再从各自同一检查点复制两个模型，用 64 或 256 的窗口读同一批新文字。后续每次更新 4096 个词元，128 次，学习率 0.0005。窗口指每层能直接看到的词元范围。所有评测都采用相同完整窗口。",
    "题目选择仅使用读新文章前的数据，只比较两个模型都能准确答对、且给正确完整答案的概率相差不超过约 1.11 倍的同一道题（按记录取整后相差不超过 0.15 比特）。分母是每个种子自己的入选题数，种子间等权。选题、主终点、容许误差和八个种子的方向预测均在本轮训练前写入 protocol.txt。旧有数据单独报告。",
    f"新组共 {audit['n_eligible']} 个种子-题目组合符合主条件，逐种子题数 {base['counts']}。其中 {audit['high_exposure_share']:.1%} 属于出现 64 或 128 次的人物。两组起初所有入选题都答对，给正确答案的概率（先短减先长）平均差 {fmt(base['initial_probability_gap_pp'])} 个百分点。",
    "主检验比较后续同用长窗口时的终点表现。先短和先长的平均保留率分别为 "+fmt(base["pct_64_256"])+"% 与 "+fmt(base["pct_256_256"])+"%。差值及近似 95% t 区间为 "+band(base["acq_short_advantage_post256"])+" 个百分点。八个新种子的答对数差依次为 "+str([r['net_answers'] for r in audit['per_seed']])+"。事先要求平均为正、且至少 6/8 个种子为正。结果"+("达到" if fresh["directional_prediction_met"] else "未达到")+"该标准。",
    "后续都用短窗口时，先短和先长的平均保留率分别为 "+fmt(base["pct_64_64"])+"% 与 "+fmt(base["pct_256_64"])+"%，差 "+band(base["acq_short_advantage_post64"])+" 个百分点。后续都用长窗口时，正确答案所需比特数的增加量，先短减先长为 "+band(base["acq_short_minus_long_bit_drift_post256"])+" 比特；数值越低代表相对起点损失的把握越少。",
    "回到原来的问题：在起初选定的同一批题上，固定学习事实的窗口为短时，把后续窗口从短改成长，保留率差为 "+band(base["long_post_advantage_acq64"])+" 个百分点；固定学习窗口为长时，差为 "+band(base["long_post_advantage_acq256"])+" 个百分点。",
    "八个新种子在不同入选条件下的主比较（先短后长减先长后长，百分点，括号内为每种子样本数）",
]
for c in ("5","10","15","25","all"):
    label="全部共同答对" if c=="all" else f"相差不超过 {int(c)/100:.2f} 比特"
    parts.append(f"{label}　{band(fresh[c]['acq_short_advantage_post256'])}　{fresh[c]['counts']}")
parts.extend(["旧的六个种子按同一主条件重新分析的差为 "+band(prior["15"]["acq_short_advantage_post256"])+" 个百分点；它们已经用于形成假设，未并入新组。",
    f"补充诊断另要求两个模型在最容易出错的答案位置上，正确词元相对于最强错误词元的优势也接近（相差最多 0.25 比特）。新组还剩 {sum(r['n_double_matched'] for r in mrows)} 道，涉及 {len(mrows)} 个种子，平均差 {margin['mean_pp']:+.2f} 个百分点，其中 {sum(x>0 for x in d)} 个正、{sum(x==0 for x in d)} 个持平、{sum(x<0 for x in d)} 个负。样本稀少，作为诊断。CPU 重算新组初始探针，与原训练器的逐题答对判定不一致数为 {sum(len(r['different_exact_decisions']) for r in margin['cpu_checks'])}。",
    "限制：同题同分只控制可见的答题表现，不保证模型用同一种内部方式记住答案。只有两种窗口、一个小模型、单个低学习率和模板化事实。后续更新期间发生的参数变化同时受初始模型和继承的优化器状态影响。种子是实验重复单位，各题并非独立的训练重复。",
    "复现：训练环境运行 run.py，两个阶段的训练器复用上级 matched-low-lr 的代码和本地数据。对 prior 和 fresh 分别执行 analyze.py、audit.py、check_margin.py，再运行 plot.py 和 report.py。主表为 fresh/paired-results.csv，独立逐题计数为 fresh/audit.json，完整控制和筛选题号在 fresh/controls.csv 和 fresh/eligible-questions.csv。图见 retention.png。"])
(out/"RESULTS.txt").write_text("\n\n".join(parts)+"\n")
