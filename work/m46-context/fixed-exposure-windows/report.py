"""Write the verified fixed-exposure experiment in Chinese."""
import csv
import json
from pathlib import Path

out=Path(__file__).resolve().parent
def read(name): return json.loads((out/name).read_text())
def band(x): return f"{x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
def direction(flag): return "达到" if flag else "未达到"
s=read("summary.json"); g=s["combined"]
prior=read("previous/summary.json")
history=read("answer-history.json"); mask=read("mask-and-prompts.json")
with (out/"controls.csv").open() as f:
    checks=list(csv.DictReader(f))
m=g["auc"]["256-64"]
lines=["M46 / S09　固定同样阅读量时，后续训练窗口越长，遗忘越慢吗？",
       f"在 8 个全新训练种子中，后续 256 相对 64 窗口，全程平均保留率高 {m['mean']:.2f} 个百分点，正/平/负为 {m['positive']}/{m['zero']}/{m['negative']}。方向预测{direction(s['direction_prediction'])}。关于 64、128、256 依次改善的更强预测{direction(s['ordered_prediction'])}。",
       "本轮使用约 75 万参数的三层 GPT。8 个新种子分别用 64 或 256 窗口学习人物事实，共 16 个起点；每个起点复制出后续 64、128、256 三组，共 48 个新分支。固定后续学习率 0.0005、每步 4096 个目标、128 步，共 524288 个目标词元。模型读相同的网页文本，同步进行同样的事实测试，网页成绩不决定何时考旧题。",
       "原先答对的题作为每个训练起点的分母。全程平均保留率取步骤 0、8、…、128 的保留率按步数梯形积分后除以 128。每个种子对两种获取起点等权，再对八个种子等权。它描述在这一段阅读过程中平均能答对多少旧题；最后一次测验单独报告。",
       "后续窗口 / 全程平均保留率 / 第 32 步 / 第 64 步 / 第 128 步 / 终点正确答案比特数相对起点增加 / 终点网页验证损失（后两项越低越好）"]
for w in ("64","128","256"):
    lines.append(w+"　"+"　".join(f"{g[k][w]['mean']:.2f}%" for k in ("auc","p32","p64","p128"))+f"　{g['bits_final'][w]['mean']:.3f}　{g['final_web_loss'][w]['mean']:.4f}")
lines.append("两两成对差：单位为百分点，方括号为种子配对的近似双侧 95% t 区间。")
for contrast in ("128-64","256-128","256-64"):
    k=g["auc"][contrast]
    lines.append(f"{contrast}　全程 {band(k)}，正/平/负 {k['positive']}/{k['zero']}/{k['negative']}；终点 {band(g['p128'][contrast])}。")
lines.append(f"三个窗口的全程平均保留率在单一种子内严格递增的种子数：{len(g['seeds_strictly_ordered'])}/8，种子为 {g['seeds_strictly_ordered']}。方向标准与中间窗口标准见 protocol.txt。")
for acq,name in (("short","开始用短窗口学"),("long","开始用长窗口学")):
    z=s[acq]
    lines.append(f"{name}，后续 256 减 64 的全程平均差 {band(z['auc']['256-64'])}、终点差 {band(z['p128']['256-64'])} 个百分点。")
lines.append("两种起点的上述全程差之差（先短减先长）为 "+band(s["acquisition_contrast_descriptive"])+" 个百分点，描述性；两种初始掌握的题目会不同。")
lines.append("正确答案的把握：在起初答对的同一批题上，长窗口相对短窗口的平均答案比特增加量差（越低越好），全程 "+band(g["bits_auc"]["256-64"])+"，终点 "+band(g["bits_final"]["256-64"])+"。")
lines.append("答案历史的探索性分解：全程长减短的保留率差可拆分为一直答对的部分 "+band(history["steady"])+" 个百分点，及以前某次未答对但当前再次答对的部分 "+band(history["again"])+" 个百分点。每 8 步采样一次。这个指标不能确定内部知识是否曾消失。")
old=prior["combined"]["auc"]["256-64"]
lines.append("前一批 401–408 的轨迹仅重算 64/256 两端，按相同的每 8 步采样和学习率等条件，得到 "+band(old)+" 个百分点，正/平/负为 "+f"{old['positive']}/{old['zero']}/{old['negative']}。没有合并为新种子的重复。")
lines.append(f"核查：16 个起点各自的 3 个分支初始逐题记录一致，按种子所有窗口下的实际后续输入哈希一致，8 个种子的哈希各异。初始准确答题为 {min(int(r['initially_correct']) for r in checks)}–{max(int(r['initially_correct']) for r in checks)} 条（每种子共 320 条可考）。三个窗口的可见边界已用单层干预测试；所有新种子的事实题最长评分输入为 {max(r['longest'] for r in mask['prompts'])} 个词元。48 个分支的积分与终点由整数逐题计数独立复核。")
lines.extend(["适用范围：一个小模型、一份网页语料分片、一种事实任务和一个学习率。按阅读量比较与按新文章预测水平比较回答不同的问题。窗口是每层直接可见范围。本轮不测达到同样网页成绩所需时间。",
    "逐种子、逐时点数据在 observations.csv，分支汇总在 arm-results.csv，配对主结果在 paired-auc.csv；图见 retention.png。previous/ 是旧组重算结果。",
    "复现顺序：build.py，训练环境运行 run.py 和 check_masks.py，分析环境运行 analyze.py --previous、analyze.py、audit_history.py、plot.py、report.py。"])
(out/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
