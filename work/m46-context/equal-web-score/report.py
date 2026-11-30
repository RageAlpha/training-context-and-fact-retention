"""Render the result sheet from audited held-out results and the two analysis plans."""
import csv
import json
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent
def read(name):
    return json.loads((out/name).read_text())
s=read("summary.json")
targets=read("targets.json")
audit=read("audit.json")
swap=read("panel-swap.json")
with (out/"matches.csv").open() as f:
    rows=list(csv.DictReader(f))
def fmt(item,places=2):
    if not item or item["mean"] is None: return "样本不足"
    desc=f"{item['mean']:+.{places}f}"
    if item["ci"]: desc+=f" [{item['ci'][0]:+.{places}f}, {item['ci'][1]:+.{places}f}]"
    return desc
lines=[
    "M46 / S09　控制网页预测水平后的事实保留实验",
    "试跑使用两个已有的 75 万参数 GPT（种子 201、202），正式实验使用八个新种子 401–408。每个种子仅有一个事实学习检查点。各分支先共同用 256 窗口学习合成人物属性，再以 64 或 256 的每层可见范围及 0.0005、0.001、0.002 的学习率读新文章。六个分支共享文本顺序、检查点和优化器状态，每步 4096 个目标词元。均最多 128 步。网页探针、事实探针都在统一的完整注意力窗口下进行。",
    f"主目标是相对各自共同起点的网页验证损失下降 {targets['primary']:.2f} nat/词元；较早次目标是下降 {targets['secondary']:.2f}。对每个种子的六条路线，目标也是同一绝对损失。预先规定用 12 个试跑分支中最小的终点改善量乘 90% 并向下取整选目标，不用事实保留率选目标。每 2 步测一次，第一个跨越目标的两次测量间线性插值；估计步数可为小数，实际越过目标的测量点另报。",
    f"正式实验 {s['reached_primary']}/48 个分支达到主目标，可完整配对的种子为 {s['primary']['complete_seeds']}。主目标报表逐种子等权。表内每个分支的独立均值按其实际达标种子计算；总体差值只使用六个分支全部达标者。保留率的分母是分支起点已经答对的题。",
    "学习率　后续窗口　已达标种子数　达标平均步数　达标时平均保留率　固定读完 128 步平均保留率"]
for rate in (.0005,.001,.002):
    for w in (64,256):
        key=f"{rate}-{w}"
        a=s["primary"]["arms"][key]
        b=s["fixed128"]["arms"][key]
        def val(item): return "—" if item["mean"] is None else f"{item['mean']:.2f}"
        lines.append(f"{rate}　{w}　{a['step']['n']}　{val(a['step'])}　{val(a['retention'])}%　{val(b['retention'])}%")
for key,title in (("primary","主水平"),("secondary","较早水平"),("fixed128","固定阅读量")):
    g=s[key]
    lines.append(title+"：配齐六个分支的种子数 "+str(len(g["complete_seeds"])))
    for k,title2 in (("retention_long_minus_short","长窗口减短窗口保留率（百分点）"),
                     ("retention_low_minus_high","低学习率减高学习率保留率（百分点）"),
                     ("step_long_minus_short","长窗口减短窗口的步数"),
                     ("step_low_minus_high","低学习率减高学习率的步数"),
                     ("audit_web_long_minus_short","副面板损失差：长窗口减短窗口"),
                     ("audit_web_low_minus_high","副面板损失差：低学习率减高学习率")):
        item=g.get(k)
        lines.append(f"{title2}　{fmt(item,4 if 'web' in k else 2)}")
    if g.get("retention_long_minus_short"):
        m=g["retention_long_minus_short"]
        lines.append(f"长窗口优势逐种子：正 {m['positive']}，平 {m['ties']}，负 {m['negative']}。")
lines.append("低减高学习率的保留率差：主水平差值减去同一批种子的固定阅读量差值为 "+fmt(s["matched_minus_fixed"]["retention_low_minus_high"])+" 个百分点。")
lines.append("主要方向预测（平均为正，八个起点中至少六个为正）"+("达到。" if s["registered_direction_met"] else "未达到或覆盖不足。"))
g=s["primary"]
lines.append("不插值、只用第一个实际达标检查点的长窗口优势："+fmt(g.get("actual_retention_long_minus_short"))+" 个百分点。")
r=[float(x["actual_overshoot"]) for x in rows if x["comparison"]=="primary" and x["step"]]
if r: lines.append(f"实际越过目标的检查点损失比目标平均低 {mean(r):.4f}、最多低 {max(r):.4f} nat/词元。")
lines.append("主面板和副面板各用固定且互不重叠的 16384 个目标词元，均来自未用于训练的网页文本。副面板不参与主要停点选择。补充对调面板后配齐六个分支的种子数为 "+str(sum(r["hits"]==6 for r in swap["seeds"].values()))+"。对调后的长窗口优势为 "+fmt(swap.get("window"))+" 个百分点；低减高学习率差为 "+fmt(swap.get("rate"))+" 个百分点。")
lines.append(f"核查：重放全部 12 个试跑分支，后续训练文本哈希均与旧运行相同；旧有时点答对标记改变 {sum(x['changed_exact_answers'] for x in audit['calibration'])} 个。已从原始逐题记录、十进制阈值独立复算 {audit.get('verified_primary_arms')} 个正式分支。")
lines.extend(["区间为按独立训练种子配对的近似双侧 95% t 区间。匹配网页预测表现会改变实际阅读的字数和更新次数；该比较回答达到指定预测成绩的训练路线对旧知识的保留程度。结果只涉及这一模型、一个网页分片、一个事实模板系统与这些成绩水平，不能直接推广到其他能力。",
    "protocol.txt、calibration.txt 和 targets.json 为实验规则与阈值。matches.csv 给出每分支的配对与实际达标结果；seed-effects.csv 为每种子的对比；controls.csv 和 audit.json 为训练文本、检查点和独立核查。图见 retention.png。",
    "复现顺序：build.py → run.py pilot → calibrate_targets.py → run.py fresh → analyze.py → audit.py / panel_swap.py / plot.py → report.py。训练使用 agent-context-use 环境，带 SciPy 或 Matplotlib 的分析使用 kbs_revision 环境。"])
(out/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
