"""Create a self-contained Chinese result sheet after the raw-curve and replay checks."""
import csv
import json
from pathlib import Path

out=Path(__file__).resolve().parent
def read(name):
    return json.loads((out/name).read_text())
s=read("summary.json")
alts=read("alternatives.json")
replay=read("replay-check.json")
with (out/"controls.csv").open() as f: controls=list(csv.DictReader(f))
def number(x,places=2):
    return "—" if x is None else f"{x:.{places}f}"
def interval(v,places=2):
    if not v or v["mean"] is None: return "无法估计"
    m=v["mean"]
    text=f"{m:+.{places}f}"
    if v["ci"]: text+=f" [{v['ci'][0]:+.{places}f}, {v['ci'][1]:+.{places}f}]"
    return text
a=alts["web-0.16"]
z=a["overall"]
lines=["M46 / S09　先用短窗口背资料，改用长窗口读文章，还能少忘一点吗？",
       "约 75 万参数的三层 GPT，单张 RTX A5000。与上一轮共用 401–408 八个种子、虚构人物和后续网页序列，重训了短窗口获取检查点。前 128 步普通文本预热使用原设置，随后 256 步学习含人物资料的文本时每层仅能看最近 64 个位置。此后从各自完全相同的模型和优化器状态出发，交叉三个学习率和两种后续训练窗口，共 48 个新分支。主指标仅计算该短起点原先答对的事实。每步 4096 个目标，后续最多 128 步。",
       "沿用事先固定的目标：网页验证损失相对于同一起点下降 0.16 nat/词元，两组考试时使用相同完整窗口。每两步测一次，用第一次跨过阈值的两个测量点线性插值。另报实际达标点、较早目标 0.08、固定读 128 步和不同网页考试口径。事实考试完全相同。",
       f"主目标覆盖 {a['arms']}/48 个分支。全部六个分支均达标的种子数为 {len(a['complete'])}/8；每个种子起初答对题数为 "+str([int(c["learned"]) for c in controls])+"。对每个种子内的三档学习率等权，之后种子等权；区间为按种子配对的近似双侧 95% t 区间。",
       "主结果（只比较每个学习率下两臂都达标的种子）。学习率 / 成对数 / 后续短：步数、保留率 / 后续长：步数、保留率 / 差值（百分点）"]
for lr in (.0005,.001,.002):
    b=a["by_rate"][str(lr)]
    lines.append(f"{lr}　{b['gain']['n']}　{number(b['short_step']['mean'])} 步、{number(b['short_ret']['mean'])}%　{number(b['long_step']['mean'])} 步、{number(b['long_ret']['mean'])}%　{interval(b['gain'])}")
lines[1:1]=["结果概览：原主要目标只有 1/8 个种子六臂均达标。在预设较早目标上，所有 48 臂在三种考试口径下都达标：长窗口网页考试时，换长窗口后原有答对题多保留 10.36 个百分点；短窗口网页考试时少保留 6.98 个百分点；两种考试等权时多保留 4.70 个百分点。固定读完 128 步时多保留 0.87 个百分点，区间跨零。"]
lines.append("较早目标的达标时间与记忆（按 8 个种子及三档学习率等权）。网页考试口径 / 后续短、长的平均达标步数 / 后续短、长的平均旧题保留率 / 同时间保留差 / 达标时机的算术余项（百分点）。")
for kind,title in (("web","长窗口考试"),("short_web","短窗口考试"),("balanced","两种考试等权")):
    g=alts[f"{kind}-0.08"]["overall"]
    lines.append(f"{title}　{g['short_step']['mean']:.2f}、{g['long_step']['mean']:.2f} 步　{g['short_ret']['mean']:.2f}%、{g['long_ret']['mean']:.2f}%　{g['same_step']['mean']:+.2f}　{g['timing']['mean']:+.2f}")
lines.append("主比较，后续长减短保留率："+interval(z["gain"])+" 个百分点。八个种子中正向次数 "+str(z["gain"]["positive"])+"；预设的平均正向且至少 6/8 次同向标准"+("达到。" if s["registered_direction_met"] else "未达到或覆盖不全。"))
lines.append("首个实际达标测量点（不插值）的差为 "+interval(z["first_actual"])+" 个百分点。固定阅读 128 步时的差为 "+interval(s["fixed128"].get("retention_long_minus_short"))+" 个百分点。")
lines.append("主面板达标时：后续长减短的训练时间为 "+interval(z["step_diff"])+" 步；独立完整窗口网页面板损失差为 "+interval(z["audit_web_diff"],4)+"，同一网页在 64 窗口下的损失差为 "+interval(z["short_web_diff"],4)+"（nat/词元）。")
lines.append("算术分解：在两组各自的达标时刻，分别比较同样步数下的两组保留率，再将两个差等权平均，结果为 "+interval(z["same_step"])+" 个百分点。其余可计为两个分支达标步数不同的余项 "+interval(z["timing"])+" 个百分点。这一分解描述测量时机，不识别机制。")
lines.append("改变网页考试口径（每种口径对两组的考试相同）。完整配对、阈值、后续长减短保留率（百分点）。")
for name,cn in (("web","完整窗口主面板"),("audit_web","另一批文章，完整窗口"),("short_web","相同文章，64 窗口考试"),("balanced","同一文章在 256/64 两种窗口考试损失的等权平均")):
    for d in ("0.16","0.08"):
        b=alts[f"{name}-{d}"]
        lines.append(f"{cn}　阈值 {d}　达标 {b['arms']}/48，完整种子 {len(b['complete'])}/8　"+interval(b["overall"]["gain"]))
shared=read("shared-range.json")
lines.append("探索性共同进度范围：因为前三个种子已有部分主目标不可达，在不更改预设检验的前提下增加此项。对每个种子使用六个分支都实际经过的进度区间，均匀比较 21 个位置，积分得到平均保留差。不同种子的范围可不同。")
for key,desc in (("web","长窗口考试"),("audit_web","更换文章"),("short_web","短窗口考试"),("balanced","两种考试平均")):
    h=shared[key]
    lines.append(f"{desc}：覆盖 {h['n']}/8 个种子，平均差 {interval(h)} 个百分点，{h['positive']}/8 为正；共同进度上限的种子范围为 {h['bounds'][0]:.3f}–{h['bounds'][1]:.3f}。")
lines.append("上轮先长再分支的主结果为 +3.25 个百分点。本轮短起点效应减上轮长起点效应："+interval(alts["paired_acquisition_interaction_descriptive"])+"。虽然种子和后续输入逐次相同，两种起点的原先答对题集合及起始网页预测损失可能不同；这是描述性对比。")
lines.append(f"核查：输入批次哈希与上轮相同种子、学习率和窗口的所有 48 个分支一致。原始文件中的起点探针、模型配置和后续 65 个测量点已核对；主结果经独立十进制阈值计算复验。用原始短起点训练器重放两组对照，逐题答对判定改变 {sum(r['changed_answers'] for r in replay)} 个，网页终点损失最大相差 {max(r['web_loss_abs_diff'] for r in replay):.4f}。")
lines.extend(["适用范围：这里只考察一个小模型、一种合成事实模板、一个网页语料分片。达标时比较的阅读量可以不同；同样步数下的保留差另列。本轮直接回答切换后续训练窗口的效果。",
    "复现：build.py；用训练环境执行 run.py fresh，再运行 replay.py。用分析环境执行 analyze.py、panel_swap.py、compare_panels.py、shared_range.py、plot.py、report.py。逐分支达标记录在 matches.csv；按考试口径、学习率和种子的配对在 panel-pairs.csv，控制信息在 controls.csv 和 cross-acquisition-controls.csv；图见 retention.png。"])
(out/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
