"""Produce a Chinese report with the registered paired contrasts and their uncertainty."""
import csv
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
def metric(m):
    return f"{m['mean']:+.2f} [{m['ci'][0]:+.2f}, {m['ci'][1]:+.2f}]"
lines=["M46 / S09　读新文章时的学习率怎样影响事实保留与窗口优势？",
       "单卡 RTX A5000，754560 参数、3 层 GPT。先学 320 条虚构人物事实，再从同一学习起点读相同的网页文字。两组每步 4096 个目标词元，同样训练 128 步；64 和 256 是每层可直接看的窗口长度。学习率仅在读新文章阶段改变，事实测验条件始终一致。",
       "原有 8 个种子 201–208，共 96 个条件分支，含 32 个已知的低学习率结果与 64 个新结果。独立复验 301–306，共 48 个新增分支，同时更换了模型初始化、虚构人物资料和网页文本的采样。同一个种子内严格配对；两轮分别分析。两个阶段各有自己的训练前本地方案。",
       "主结果按每个模型分支前答对的题计分，再对两种学事实窗口、各训练种子等权。长窗口优势为同一事实学习起点，后续读文章用 256 减用 64 的保留率差（百分点）。区间是按种子配对的双侧近似 95% t 区间。"]
for name,folder,n,min_wins in (("原有八个种子",root,8,6),("六个新种子复验",root/"replication",6,4)):
    s=json.loads((folder/"summary.json").read_text())
    with (folder/"paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (folder/"controls.csv").open() as f:
        checks=list(csv.DictReader(f))
    lines.extend([name, "后续学习率 / 终点平均保留率 / 后续短窗口保留率 / 后续长窗口保留率 / 长减短差值及区间（百分点）"])
    for rate in (r for r in (".0005",".001",".002") if str(float(r)) in s):
        key=str(float(rate))
        z=s[key]["128"]
        lines.append(f"{key}　{z['retention_both']['mean']:.2f}%　{z['retention_64']['mean']:.2f}%　{z['retention_256']['mean']:.2f}%　{metric(z['window_gain'])}")
    c=s["changes"]
    a=c["window_gain"]
    lines.append(f"主要预测：0.002 的终点长窗口优势减去 0.0005 的优势为 {metric(a)} 个百分点，{a['losses']}/{n} 个种子为负。对平均负、至少 {min_wins}/{n} 为负的方向标准，结果为"+("达到。" if a["mean"]<0 and a["losses"]>=min_wins else "未达到。"))
    lines.append(f"学习率从 0.0005 升至 0.002 的终点平均保留率差为 {metric(c['retention_both'])} 个百分点，{c['retention_both']['losses']}/{n} 个种子下降。")
    lines.append(f"高学习率下，第 32 步长窗口优势为 {metric(s['0.002']['32']['window_gain'])} 个百分点；第 32 步优势减去终点优势为 {metric(c['early_minus_final_at_high'])} 个百分点。")
    lines.append("先短后长与先长后长的比较：分母为两个起点起初都答对且给正确答案的比特差不超过 0.15 的同一道题，只用分支前信息挑题。每个种子的符合题数为 "+", ".join(r["matched"] for r in checks)+"。")
    for k in (key for key in ("0.0005","0.001","0.002") if key in s):
        z=s[k]["128"]
        m=z["short_acq_matched"]
        lines.append(f"学习率 {k}，先短后长保留 {z['matched_64_256']['mean']:.2f}%，先长后长保留 {z['matched_256_256']['mean']:.2f}%，差 {metric(m)} 个百分点，正/平/负为 {m['wins']}/{m['ties']}/{m['losses']}；用全部共同答对题时差 {metric(z['short_acq_common'])} 个百分点。")
    lines.append("提高学习率后，先短后长相对先长后长的匹配题优势变化为 "+metric(c["short_acq_matched"])+" 个百分点。")
    lines.append("补充指标（只看均值）：每种学习率下，后续长窗口相对短窗口在共同答对题上多损失的正确答案比特数；网页验证损失（四个窗口组合平均，越低越好）；长窗口与短窗口网页验证损失差。")
    for k in (key for key in ("0.0005","0.001","0.002") if key in s):
        z=s[k]["128"]
        selected=[r for r in rows if r["step"]=="128" and r["rate"]==k]
        val=mean(float(r[f"final_val_{a}_{w}"]) for r in selected for a in (64,256) for w in (64,256))
        lines.append(f"{k}　{z['bits_window_diff']['mean']:+.3f} 比特　{val:.4f}　{z['val_window_diff']['mean']:+.4f}")
    if name.startswith("六"):
        m=s["0.0005"]["128"]["short_acq_matched"]
        lines.append("新组低学习率先短后长的次要方向预测（平均为正且至少 4/6 次为正）"+("达到。" if m["mean"]>0 and m["wins"]>=4 else "未达到。"))
lines.extend(["范围与复核",
    "学习率的绝对数值依赖这套模型和优化器。语料为单个 FineWeb-Edu 分片，测试是合成事实；在两种起点上匹配起始答案概率也不等于匹配记忆的全部特征。小样本交互区间可能跨零。",
    "两个阶段的 protocol.txt 记录预测和分析规则，paired.csv 包含全部种子、时间和条件，controls.csv 记录配对批次哈希和入选题数。独立复验对应文件在 replication/。learning-rate.png 展示保留率与后续长窗口优势随步数的变化。",
    "在工作目录使用相应环境的 Python：run.py 与 replication/run.py 运行 GPU 训练，analyze.py 和 analyze.py --holdout 分析两轮数据，plot.py 画图，report.py 汇总。"])
(root/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
