"""Generate the comparison report from the paired, audited result files."""
import csv
import json
from pathlib import Path
out=Path(__file__).resolve().parent
def read(path): return json.loads(path.read_text())
def band(v,key="ci95"):
    a,b=v[key]
    return f"{v['mean']:+.2f} [{a:+.2f}, {b:+.2f}]"
def plain(v):
    return f"{v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
s=read(out/"size-comparison.json")
summary=read(out/"summary.json")
sm=read(out.parent/"summary.json")
raw=read(out/"exposure-audit.json")
with (out/"cross-size-controls.csv").open() as f: controls=list(csv.DictReader(f))
res=s["decisions"]
a=s["own"]["128-64"]["1500480"]
b=s["own"]["256-128"]["1500480"]
lines=["M46 / S09　窗口从 64 扩到 128、256：两种模型规模的配对验证",
       "本轮预设两项结果。较大模型从 64 到 128 的全程差为 "+band(a)+" 个百分点（95% 区间），正向次数 "+str(a["positive"])+"/8，收益复验判据"+("达到。" if res["short_to_medium_gain"] else "未达到。")+
       "从 128 到 256 的差为 "+band(b,"ci90")+" 个百分点（90% 区间）；整个区间位于 ±1 内的实用等效判据"+("达到。" if res["medium_to_long_equivalent"] else "未达到。"),
       "改变模型宽度 128→192、头数 4→6、前馈宽度 256→384，参数量 754560→1500480，层数均为 3。沿用 501–508 的八组种子、人物事实和网页采样；每个种子两种学习事实窗口（64/256），每个起点三个后续窗口（64/128/256）。本轮 16 个新检查点、48 个新分支。后续学习率 0.0005。固定 128 步，每步 4096 个预测目标，各分支读 524288 个词元目标。评测固定为每 8 步一次，同一事实题、完整注意力。",
       "主指标以分支时答对的事实为分母，共 17 个测量点，在 0–128 步间计算按时间加权的平均保留率。每个种子对两个事实学习起点等权，最后八个种子等权。种子用于两种模型配对。效应值是保留率百分点差。",
       "模型参数 / 后续窗口 / 全程平均保留率 / 最后一次保留率（%）"]
for name,data in (("754560",sm),("1500480",summary)):
    z=data["combined"]
    for win in ("64","128","256"):
        lines.append(f"{name}　{win}　{z['auc'][win]['mean']:.2f}　{z['p128'][win]['mean']:.2f}")
lines.append("各段全程保留率增加：配对 95% t 区间；最后一列为较大模型收益减较小模型收益。")
for k,comp in s["own"].items():
    lines.append(f"{k}　小 {band(comp['754560'])}；大 {band(comp['1500480'])}；模型间差 {band(comp['large_minus_small'])}。")
lines.append("事先声明 64→128 的收益需要 95% 区间下限大于零，且至少 6/8 个种子为正。128→256 的实际等效界限为 −1 至 +1 个百分点；两个单侧 5% t 检验等价于配对 90% 区间严格落在界限内。该结论专指全程均值。")
lines.append("分开看两种学习起点（大模型，全程，95% 区间）：")
for k,nm in (("short","开始背事实用短窗口"),("long","开始背事实用长窗口")):
    z=summary[k]["auc"]
    lines.append(f"{nm}　128−64 为 {plain(z['128-64'])}；256−128 为 {plain(z['256-128'])}。")
lines.append("两种规模在同一学习条件下都答对的题：每个种子起点有 "+str(min(int(r["common"]) for r in controls))+"–"+str(max(int(r["common"]) for r in controls))+" 条。用这些题重新估计以检查初始题集不同的影响（辅助分析）。")
for k,c in s["common"].items():
    lines.append(f"{k}　小 {band(c['754560'])}；大 {band(c['1500480'])}；模型间差 {band(c['large_minus_small'])}。")
z=summary["combined"]
lines.append("辅助结果：大模型 256 相对 64 在终点保留率的差为 "+plain(z["p128"]["256-64"])+" 个百分点；正确答案相对起点增加的比特数之差为 "+plain(z["bits_final"]["256-64"])+" 比特（越低表示正确答案获得的概率越高）。")
lines.append(f"核查：所有 {len(raw)} 个成对的获取检查点均核对了人物曝光步骤、实际人物资料词元数和两个采样随机数状态。各种子事实题哈希与上轮一致，评分输入最长 {max(r['max_input'] for r in raw)} 个词元。所有 48 对跨规模分支的后续训练数据哈希一致；同规模分支的出发记录完全相同。由原始逐题答对计数重算积分与终点。")
lines.append("范围：两种小型 GPT、同一模板系统下的合成人物事实和单个 FineWeb-Edu 语料分片；主结论基于固定阅读量、同一学习率。两种模型各自起初答对的题集会不同。不能从两种配置推出通用的最优窗口或参数规模规律。")
lines.append("protocol.txt 为事先写下的判据；arm-results.csv 和 paired-auc.csv 为大模型逐分支与种子结果；cross-size-effects.csv、size-comparison.json 为两种模型的配对结果；window-gains.png 为对照图。")
lines.append("复现顺序：prepare.py、run.py（GPU 环境），analyze.py，audit_history.py、compare_sizes.py（含 SciPy），audit_exposure.py（训练环境），plot_comparison.py、report.py。")
(out/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
