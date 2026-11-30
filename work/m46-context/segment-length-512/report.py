"""Write the paired findings and their pre-specified decision thresholds."""
import csv,json
from pathlib import Path
out=Path(__file__).resolve().parent
s=json.loads((out/"summary.json").read_text())
m=json.loads((out/"mask-check.json").read_text())
with (out/"controls.csv").open() as f: controls=list(csv.DictReader(f))
g=s["overall"]
def band(x,key="ci95"):
    lo,hi=x[key]
    return f"{x['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
x=g["auc"]["interaction"]
gain=g["auc"]["continuous"]
lines=["M46 / S09　同文同量：连续读 512 个词元后，窗口从 128 扩到 256 的保留收益会变大吗？",
       f"主结果：取消中点隔断后，扩窗收益的变化为 {band(x)} 个百分点（按种子配对的 95% 区间），正/平/负为 {x['positive']}/{8-x['positive']-x['negative']}/{x['negative']}。事先的变大判据"+("达到。" if s['registered']['stronger_when_continuous'] else "未达到。"),
       f"连续组中，256 相对 128 的全程平均保留率差为 {band(gain,'ci90')} 个百分点（90% 区间）。事先规定整个区间落在 (−1,+1) 内才判为小于实用界限。此项"+("达到。" if s['registered']['continuous_within_one'] else "未达到。"),
       "设计：复用 1500480 参数 GPT、种子 501–508、两种学习事实窗口的 16 个检查点（含原优化器及 RNG 状态）。单卡 RTX A5000，每个起点新跑 2×2 四个分支，共 64 个。后续学习率 0.0005，事实测验始终统一。每步同一批 8 个文档内连续取样的 513 词元片段，用前 512 个位置预测后继目标；每步共 4096 个目标，128 步共 524288 个。按注意力掩码决定是否在输入位置 255 与 256 之间隔断。两种布局使用相同的全套输入、目标、位置编码和损失权重，边界相邻目标也计分。因此比较的是允许跨越边界的上下文，不包含改批量、改步数或丢弃目标的影响。",
       "训练文本来自同一 FineWeb-Edu 分片，各分支为相同的真实文档内文本片段（不跨文档标记）；与上轮使用同一起点但网页采样略有不同。分母为各自学习起点已答对的虚构人物事实。每 8 步进行相同完整窗口事实测验，17 个测量点按梯形积分 / 128，再按两个事实学习窗口和 8 个种子依次等权。表内为百分比。",
       "分段方式 / 后续窗口 / 全程平均保留率 / 终点保留率"]
for l,desc in (("split","256 处隔断"),("continuous","连续读 512")):
    for win in (128,256):
        k=f"{l}_{win}"
        lines.append(f"{desc}　{win}　{g['auc']['arms'][k]['mean']:.2f}%　{g['final']['arms'][k]['mean']:.2f}%")
lines.append("配对差及 95% 区间：各布局内的 256 减 128，以及连续的差值减隔断的差值。")
for k,n in (("auc","全程平均保留率（百分点）"),("final","终点保留率（百分点）"),("bits_auc","全程正确属性值相对起点增加的比特数（越低越好）"),("bits_final","终点属性值比特增加量"),("web","终点网页验证损失（统一按原 256 位置完整验证设置）")):
    vals=g[k]
    if k=="web":
        text="；".join(f"{c} {vals[c]['mean']:+.4f}" for c in ("split","continuous","interaction"))
    else:
        text="；".join(band(vals[c]) for c in ("split","continuous","interaction"))
    lines.append(n+"　"+text)
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t
for win in (128,256):
    cells=g["auc"]["arms"]
    delta=[b-a for a,b in zip(cells[f"split_{win}"]["values"],cells[f"continuous_{win}"]["values"])]
    center=mean(delta)
    half=float(t.ppf(.975,len(delta)-1)*stdev(delta)/sqrt(len(delta)))
    lines.append(f"辅助描述：后续窗口固定为 {win} 时，仅取消中点隔断的保留率差 {center:+.2f} [{center-half:+.2f}, {center+half:+.2f}] 个百分点。")
for group,name in (("short_start","最初用 64 窗口学事实"),("long_start","最初用 256 窗口学事实")):
    z=s[group]["auc"]
    lines.append(f"{name}：隔断时扩窗 {band(z['split'])}，连续时扩窗 {band(z['continuous'])}，增益之差 {band(z['interaction'])} 个百分点。")
lines.append("输入与掩码核查：从训练文件和每组取样地址独立重算全部后续批次的 SHA256，与各 64 个分支记录一致；同起点分支的初始逐题测试与此前对应的训练检查点运行一致。16 个检查点均单独核验，同种子两类起点收到的后续训练文本也一致。单次完整模型验证显示，隔断模式与两次单独的 256 位置前向/反向计算一致到浮点误差（最大输出误差小于 0.0001，相对梯度误差小于 0.00001）。跨界扰动在隔断模式下对后半段输出无影响，连续模式下有影响。")
for k,n in (("split","隔断"),("continuous","连续")):
    lines.append(f"{n}模式下，从 128 扩到 256，每段有 {m[k]['extra_context_positions']}/512 个位置可看到额外上文，全部位置平均多看 {m[k]['mean_extra_visible_keys']:.3f} 个位置（每层直接可见）。")
lines.extend(["以上只检验一个模型大小、一档低学习率、固定阅读量、单个网页语料分片和合成事实。八个种子复用以隔离分段效应，不是独立的新模型起点。均值界限不约束每个种子或每个时刻；网页学习效果和遗忘是不同指标。",
    "protocol.txt 为本地训练前方案，paired-effects.csv 为逐种子效应，observations.csv 为 17 个测量点的逐分支结果，controls.csv、mask-check.json 记录数据和实现核查；boundary-effect.png 为配对图。复现顺序：build.py、check_mask.py、run.py（原训练环境），analyze.py、plot.py、report.py（分析环境）。"])
(out/"RESULTS.txt").write_text("\n\n".join(lines)+"\n")
