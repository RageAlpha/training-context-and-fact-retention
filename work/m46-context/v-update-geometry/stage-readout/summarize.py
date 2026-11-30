"""Aggregate at seed level; all inference uses paired widths."""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import t

DIR=Path(__file__).resolve().parent
STAGES=("value","mix","output")
NAMES=("逐词产生的 V 信息","把不同词的信息加权合并","经输出投影传出去")
WIDTHS=(320,384)
SEEDS=range(5101,5113)

def load(path):
    return json.loads(path.read_text())

def interval(x,coverage=.95,ratio=False):
    x=np.array(x,dtype=float)
    y=np.log(x) if ratio else x
    m=y.mean()
    h=t.ppf((1+coverage)/2,len(y)-1)*y.std(ddof=1)/np.sqrt(len(y))
    ans=np.array([m,m-h,m+h])
    return np.exp(ans) if ratio else ans

def format_ci(x,coverage=.95,ratio=False,places=3):
    m,l,h=interval(x,coverage,ratio)
    return f"{m:.{places}f} [{l:.{places}f}, {h:.{places}f}]"

def main():
    rows=[]
    for s in SEEDS:
        for w in WIDTHS:
            traces=load(DIR/f"{s}-{w}-stages.json")
            inputs=load(DIR/"input"/f"{s}-{w}-gain.json")
            previous=load(DIR.parent/"readout"/f"{s}-{w}-trace.json")
            assert [r["step"] for r in traces]==[r["step"] for r in inputs]==[r["step"] for r in previous]==list(range(16,129,16))
            for r,i,pr in zip(traces,inputs,previous):
                p=r["probe"]; g=i["probe"]; old=pr["probe"]
                row=dict(seed=s,width=w,step=r["step"],direct=p["direct"],
                    gw=g["gw"],gd=g["gd"],gw_shuf=np.mean([a for a,b in g["shuffles"]]),
                    gd_shuf=np.mean([b for a,b in g["shuffles"]]),
                    rel_shuf=.001*np.mean([b/a for a,b in g["shuffles"]]),
                    old_output_diff=p["stages"]["output"]["relative"]-old["relative"],
                    old_bits_diff=p["direct"]-old["direct"],
                    input_diff=g["predicted"]-p["stages"]["value"]["relative"])
                for key in STAGES:
                    for field,val in p["stages"][key].items():
                        row[key+"_"+field]=val
                base,delta=p["original_mix"],p["changed_mix"]
                row.update(coherence_base=base["coherence"],coherence_delta=delta["coherence"],
                    reconstruction=max(base["reconstruction_error"],delta["reconstruction_error"]))
                row["mix_vs_value"]=row["mix_relative"]/row["value_relative"]
                row["output_vs_mix"]=row["output_relative"]/row["mix_relative"]
                row["coherence_gain"]=np.sqrt(delta["coherence"]/base["coherence"])
                row["diagonal_gain"]=row["mix_vs_value"]/row["coherence_gain"]
                rows.append(row)
    with (DIR/"measurements.csv").open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)

    def values(k,w,step=16):
        return np.array([np.mean([r[k] for r in rows if r["seed"]==s and r["width"]==w and (step is None or r["step"]==step)]) for s in list(SEEDS)[1:]])
    def both(k,step=16):
        return [values(k,w,step) for w in WIDTHS]
    threshold=1-.05/3
    lines=["# 第一层中的宽度差从哪里出现","","第 16 步答旧题时，第一层逐词 V 信息的相对变化在窄模型中已经大 1.43 倍，合并后为 1.54 倍，传出时为 1.82 倍。把逐词变化调成同一比例，传出时仍有 1.27 倍差距。宽模型在三个位置的绝对改变量均更大，但原有信号也更强。","",
        "沿 12 对已有模型的隔断路径做两轮测量，每轮 24 条继续训练，共 48 条，每条 128 步。两个宽度每步读相同的文章、在相同人物题上测验。主分析覆盖 11 对（5102–5112），首对用于技术调试。各宽度从同一检查点在两个诊断中反复测量。干预只发生在答旧题的临时测量中，随后恢复参数。","","## 第 16 步，同等比例微调 V 后每一站变化多少","",
        "V 权重正反各移动自身长度的千分之一，方向取自跨边界阅读积累的动量所引起的权重修正。百分数以该位置原有信号为分母。两个宽度的列是算术均值，配对比值是种子内比值的几何平均（98.33% 区间）。","",
        "|位置|宽 320|宽 384|窄/宽|窄较大种子数|","|---|---:|---:|---:|---:|"]
    for k,label in zip(STAGES,NAMES):
        a,b=both(k+"_relative")
        lines.append(f"|{label}|{100*a.mean():.4f}%|{100*b.mean():.4f}%|{format_ci(a/b,threshold,True)}|{(a>b).sum()}/11|")
    lines+=["","同时检验相邻两站的额外放大。"]
    for k,label in (("mix_vs_value","从逐词到合并"),("output_vs_mix","从合并到输出")):
        a,b=both(k)
        lines.append(f"\n{label}的相对传递倍率，窄/宽为 {format_ci(a/b,threshold,True)}。")
    lines+=["","## 逐站把变化直接调到相同大小","",
        "恢复 V，在每一站将自身的原方向信号设为该站原有信号的 0.1%，保持其他位置照常计算。下表给出第一层最终输出相对变化，以及对正确答案 log₂ 概率的即时影响（bit，正负干预的中心差分）。","",
        "|等幅位置|最终输出，窄 / 宽|最终输出窄/宽 [95%]|正确答案变化，窄 / 宽|配对答案变化差 [95%]，bit|","|---|---:|---:|---:|---:|"]
    for k,label in zip(STAGES,NAMES):
        a,b=both(k+"_matched_final");u,v=both(k+"_matched_bits")
        lines.append(f"|{label}|{100*a.mean():.4f}% / {100*b.mean():.4f}%|{format_ci(a/b,.95,True)}|{u.mean():.5f} / {v.mean():.5f}|{format_ci(u-v,places=5)}|")
    lines+=["","## 区分相对变化和绝对变化","",
        "RMS 是按有效旧题位置、通道和事先固定的题权平均后的均方根，用同一位置的绝对变化除以基线便是相对变化。","",
        "|位置|原有 RMS，窄 / 宽|绝对变化 RMS，窄 / 宽|","|---|---:|---:|"]
    for k,label in zip(STAGES,NAMES):
        a,b=both(k+"_baseline_rms");u,v=both(k+"_rms")
        lines.append(f"|{label}|{a.mean():.4f} / {b.mean():.4f}|{u.mean():.6f} / {v.mean():.6f}|")
    lines+=["","## 为什么从逐词信号就可能看出差别","",
        "同一个词在进入 V 之前是向量 X，现有权重 W 产生原始信息，更新 D 产生变化。把原始信息或变化的长度，除以在随机输入通道取向下的均方根参考值，得到 g(W)、g(D)。逐词相对变化精确等于 0.001 × g(D)/g(W)。这项分解检查旧题的输入与权重、更新分别有多匹配。","",
        "|因子|宽 320|宽 384|窄/宽 [97.5%]|","|---|---:|---:|---:|"]
    for k,label in (("gw","原有 V 权重 g(W)"),("gd","V 更新 g(D)")):
        a,b=both(k)
        lines.append(f"|{label}|{a.mean():.4f}|{b.mean():.4f}|{format_ci(a/b,.975,True)}|")
    a,b=both("rel_shuf")
    lines.append(f"\n在每个种子、每个测量点用八套固定随机变换打乱权重与更新所对应的输入通道（保留各自奇异值）。第 16 步获得的逐词相对变化为宽 320 的 {100*a.mean():.4f}% 和宽 384 的 {100*b.mean():.4f}%，配对比为 {format_ci(a/b,.95,True)}。")
    lines+=["","## 混合不同来源词时","",
        "用 Q 和 K 重建每个注意力头对来源词的权重。真实混合向量的平方长度，除以独立打乱各来源正负号时的期望平方长度，得到同向相加或相互抵消的指标。把原始值和更新分别计算，可以将逐词到合并的相对传递倍率拆成两个相乘的因素。"]
    for k,label in (("diagonal_gain","仅保留每个来源自身平方贡献的因素"),("coherence_gain","不同来源间同向相加或抵消的因素")):
        a,b=both(k)
        lines.append(f"\n{label}：宽 320 / 384 均值为 {a.mean():.4f} / {b.mean():.4f}，配对比 {format_ci(a/b,.95,True)}。")
    lines+=["","## 八个测量时刻与核查","",
        "|位置|先在种子内对八次取平均，宽 320 / 384|窄/宽 [95%]|","|---|---:|---:|"]
    for k,label in zip(STAGES,NAMES):
        a,b=both(k+"_relative",None)
        lines.append(f"|{label}|{100*a.mean():.4f}% / {100*b.mean():.4f}%|{format_ci(a/b,.95,True)}|")
    e=max(r[k+"_replay_error"] for r in rows for k in STAGES)
    size=max(abs(r[k+"_matched_size"]-.001) for r in rows for k in STAGES)
    lines+=["",f"共核查 {len(rows)} 个模型时刻。逐站直接注入原始扰动与真实 V 干预的即时概率效应相差最多 {e:.8f} bit；等幅设置的最大比例误差 {size:.2e}。与上轮独立回放相比，注意力输出相对变化的平均绝对差为 {np.mean([abs(r['old_output_diff']) for r in rows]):.2e}，即时答案反应的平均绝对差为 {np.mean([abs(r['old_bits_diff']) for r in rows]):.2e} bit。另一次回放计算的逐词输入分解和直接干预的逐词相对变化平均相差 {np.mean([abs(r['input_diff']) for r in rows]):.2e}。重建注意力混合向量的最大相对误差为 {max(r['reconstruction'] for r in rows):.2e}。",
        "", "结果适用于这两种宽度、这批模型和旧题。第 16 步是第一个测量点，各站点按计算顺序排列。这些测量定位了即时信号，尚不能据此预测训练全程多答对几道题。",
        "", "[主实验方案](PLAN.md) · [逐词分解方案](INPUT-PLAN.md) · [原始汇总数据](measurements.csv)"]
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    main()
