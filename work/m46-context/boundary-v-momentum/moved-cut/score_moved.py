"""Summarize paired effects and prospective errors by independent seed."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from design import CONTROL, PREVIOUS, SEEDS, WIDTHS, OFFSETS, common, measures, read, output_csv

def row_mean(rows, key, **filter_by):
    vals = [r[key] for r in rows if all(r[k] == v for k,v in filter_by.items())]
    assert vals
    return np.mean(vals)

def vector(rows, key, **filters):
    return np.array([row_mean(rows, key, seed=s, **filters) for s in SEEDS])

def interval(values, coverage=.95, digits=3):
    values = np.asarray(values)
    avg = values.mean()
    half = values.std(ddof=1)*t.ppf((1+coverage)/2, len(values)-1)/math.sqrt(len(values))
    return f"{avg:+.{digits}f} [{avg-half:+.{digits}f}, {avg+half:+.{digits}f}]"

def load_run(s,w,b,d):
    r = read(HERE / "runs" / f"{s}-{w}-b{b}-d{d}.json")
    assert (r["seed"],r["width"],r["cut"],r["offset"]) == (s,w,b,d)
    assert len(r["trace"]) == (0 if d == -1 else r["steps"])
    assert len(r["batch_hashes"]) == r["steps"]
    assert r["checked_forwards"] == (1 if d == -1 else 2)*r["steps"]
    return r

def main():
    rows, audits = [], []
    for s in SEEDS:
        ix = common(s)
        for w in WIDTHS:
            for b in (128,192):
                control = load_run(s,w,b,-1)
                for d in OFFSETS:
                    raw = load_run(s,w,b,d)
                    n = raw["steps"]
                    assert raw["batch_hashes"] == control["batch_hashes"][:n]
                    assert raw["probes"]["0"] == control["probes"]["0"]
                    trace = raw["trace"]
                    audits.append(dict(seed=s,width=w,cut=b,offset=d,steps=n,
                        reconstruction=max(max(k["split_err"],k["clip_err"],k["full_err"]) for k in trace),
                        mean_correction=np.mean([k["chosen_norm"] for k in trace])))
                    for h in (16,128) if n == 128 else (16,):
                        gain = measures(raw,ix,h)-measures(control,ix,h)
                        endpoint = [np.asarray(list(a["probes"][str(h)]["per_fact_ok"]))[ix] == "1" for a in (raw, control)]
                        last = (endpoint[0].mean()-endpoint[1].mean())*100
                        rows.append(dict(seed=s,width=w,cut=b,offset=d,steps=h,questions=len(ix),hit=gain[0],bits=-gain[1],
                            endpoint=last,web=raw["web"][str(h)]-control["web"][str(h)]))
    assert len(rows)==112 and max(x["reconstruction"] for x in audits)<.001
    output_csv(HERE/"paired-results.csv",rows)
    output_csv(HERE/"gradient-audit.csv",audits)
    with (HERE/"predictions.csv").open() as f:
        preds=list(csv.DictReader(f))
    models=("relative","two_groups","absolute","constant","zero")
    index={(r["seed"],r["width"],r["cut"],r["offset"],r["steps"]):r for r in rows}
    scored=[]
    for p in preds:
        idx=tuple(int(p[k]) for k in ("seed","width","cut","offset","steps"))
        r=index.pop(idx)
        y=r["bits" if r["steps"]==16 else "hit"]
        scored.append(dict(seed=idx[0],width=idx[1],cut=idx[2],offset=idx[3],steps=idx[4],obs=y,
                           **{m:float(p[m]) for m in models}))
    assert not index
    output_csv(HERE/"prospective-scored.csv",scored)
    lines=["# 移动新文章的切口后，哪些猜词影响旧知识？","",
        "A5000 完成 128 条新的配对继续训练，另有 4 条历史中点的技术回放。104 条训练至 16 步，24 条至 128 步。两种宽度各用同一批 8 个种子，每个种子的旧题仅计两种模型原来都答对的那部分。每个切口都有自己独立训练的全隔断参照。下表报告相对各自参照的收益，每个数先在种子内配对。","","## 短程、长程与相同词元的位置对照","",
        "|切口与宽度|第 1–8 次|第 9–16 次|第 65–72 次|","|---|---:|---:|---:|"]
    for b in (128,192):
        for w in WIDTHS:
            cells = [interval(vector(rows,"bits",steps=16,cut=b,width=w,offset=d)) for d in OFFSETS]
            lines.append(f"|前 16 步平均，切口 {b}，宽 {w}（bit/题）|"+"|".join(cells)+"|")
    def val(d,field,steps,**extra):
        return vector(rows,field,steps=steps,offset=d,**extra)
    short=val(0,"bits",16)-val(64,"bits",16)
    long=val(0,"hit",128)-val(64,"hit",128)
    for field,label in (("bits","每题正确答案损失改善，bit"),("hit","每百旧题多答对的题数")):
        cells=[interval(val(d,field,128),digits=3 if field=="bits" else 2) for d in (0,64)]
        lines.append(f"|前 128 步平均，切口 192，宽 320（{label}）|{cells[0]}|未运行|{cells[1]}|")
    lines += ["","各单项为种子配对 95% t 区间。两个事先指定的主对比使用 97.5% 区间。",
        f"- 16 步平均，近八与远八相比，旧答案损失多降低 {interval(short,.975)} bit/题，{sum(short>0)}/8 个种子为正（先平均两宽度与两切口）。",
        f"- 128 步平均，宽 320、切口 192，近八与远八相比每百题多答对 {interval(long,.975,2)} 道，{sum(long>0)}/8 个种子为正。",
        f"- 固定同一批词元在绝对位置 192–199，只移动切口。靠近切口时相对其各自隔断参照的 16 步收益，减去离切口 64 时的收益为 {interval(val(0,'bits',16,cut=192)-val(64,'bits',16,cut=128))} bit/题。该差同时包含切口改变后整条训练轨迹的变化。",
        f"- 长程末步，近八与远八相对各自全隔断每百题多答对 {interval(val(0,'endpoint',128),digits=2)} 与 {interval(val(64,'endpoint',128),digits=2)} 道；对应的固定网页损失变化为 {interval(val(0,'web',128),digits=5)} 与 {interval(val(64,'web',128),digits=5)}。","",
        "## 从原切口向两个新切口作数值预测","",
        "只用历史切口 256 定标，预测某个种子时剔除该种子的历史数据。N、F 分别是其余七个种子在同宽度、同测量时长的近八和远八收益均值。d 是这八次预测的起点离本轮切口的距离。候选为 F+(N−F)×2^(−d/8)。R² 的分母为相应整组实测值的离差平方和。","",
        "|测量时长与单位|预测方法|测试项数|MAE|RMSE|R²|","|---|---|---:|---:|---:|---:|"]
    names=dict(relative="随切口移动，指数衰减",two_groups="只分紧邻和其他位置",absolute="以旧位置 256 为中心",constant="同宽度的两组均值",zero="固定猜零")
    for h in (16,128):
        group=[r for r in scored if r["steps"]==h]
        obs=np.array([r["obs"] for r in group])
        for m in models:
            err=np.array([r[m]-r["obs"] for r in group])
            lines.append(f"|{h} 步（{'bit/题' if h==16 else '道/百题'}）|{names[m]}|{len(err)}|{abs(err).mean():.4f}|{np.sqrt(np.mean(err**2)):.4f}|{1-err@err/np.sum((obs-obs.mean())**2):.3f}|")
    lines += ["","以下为其他模型 MAE 减去指数模型 MAE 的种子配对差及描述性 95% 区间。正值有利于指数模型。",""]
    for h in (16,128):
        for m in models[1:]:
            diffs=[np.mean([abs(r[m]-r["obs"])-abs(r["relative"]-r["obs"]) for r in scored
                    if r["steps"]==h and r["seed"]==s]) for s in SEEDS]
            lines.append(f"- {h} 步，{names[m]}，{interval(diffs,digits=4)}。")
    replay_errors=[]
    for w in WIDTHS:
        for d in (-1,0):
            s=SEEDS[0]
            ref=read(CONTROL/f"{s}-{w}-none.json") if d<0 else read(PREVIOUS/f"{s}-{w}-front8.json")
            replay_errors.append(measures(load_run(s,w,256,d),common(s),16)-measures(ref,common(s),16))
    maxerr=np.abs(replay_errors).max(axis=0)
    lines += ["","## 复核与范围","",
        f"正式训练中，对所有实际送入模型的网页位置及标签逐批核对哈希；对每层核对实际使用的遮罩。分解、裁剪与重建 V 动量的最大相对误差为 {max(x['reconstruction'] for x in audits):.2e}。在原切口的 4 条短回放中，正确率与答案损失的最大绝对偏差分别为 {maxerr[0]:.4f} 道/百题与 {maxerr[1]:.5f} bit/题。首次回放在第零步遇到模型尚未创建遮罩属性，修正读取方式后从头开始；正式分支均在修正后启动。",
        "16 步的答案损失描述模型为正确答案分配的概率；128 步的整题正确率要求整个答案都猜对。预设的训练时长、切口与宽度组合不同。两种长度的预测复用了部分轨迹，评估独立单位始终为 8 个种子。大量分支共用旧模型与文章，人工切口均在原文内部。外部新语料、其他优化器、真实文档边界以及不同模型家族仍有待验证。","",
        "[冻结方案](PLAN.md) · [冻结预测](predictions.csv) · [逐条件数据](paired-results.csv) · [前瞻误差](prospective-scored.csv) · [梯度核查](gradient-audit.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
