"""Validate every observed run and estimate paired effects by independent seed."""
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "segment-length-512"
RATES = (0.0005, 0.001, 0.002)
SEEDS = range(501, 509)
STEPS = range(0, 129, 8)
LAYOUTS = ("split", "continuous")
ACQS = (64, 256)

def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def interval(values):
    m = mean(values)
    half = t.ppf(0.975, len(values)-1) * stdev(values) / sqrt(len(values))
    return m, m-half, m+half

def estimate(values):
    m, lo, hi = interval(values)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"

def analyze():
    with (BASE / "controls.csv").open() as f:
        controls = {(int(r["seed"]), int(r["acquisition"])):r for r in csv.DictReader(f)}
    corpus = np.memmap(BASE / "engine/data/fineweb_v1024/train.bin", mode="r", dtype=np.uint16)
    curves, pairs = [], []
    cells = {}
    for seed in SEEDS:
        starts = np.load(BASE / f"starts/{seed}.npy")
        assert starts.shape == (128, 8)
        h = hashlib.sha256()
        for batch in starts:
            stream = corpus[batch[:, None] + np.arange(513)].astype(np.int64)
            assert not (stream == 0).any()
            h.update(stream.tobytes())
        for acquisition in ACQS:
            ctrl = controls[seed, acquisition]
            assert h.hexdigest() == ctrl["phase2_sha256"]
            relative = Path(f"acq{acquisition}/split/seed{seed}-w128.jsonl")
            baseline = json.loads((BASE / relative).read_text())
            cfg = baseline["config"]
            assert hashlib.sha256(Path(cfg["gckpt"]).read_bytes()).hexdigest() == ctrl["trunk_sha256"]
            initial = baseline["probes"]["0"]
            learned = [i for i,b in enumerate(initial["per_fact_ok"]) if b == "1"]
            assert len(learned) == int(ctrl["learned"])
            for rate in RATES:
                root = BASE if rate == RATES[0] else OUT / str(rate)
                for layout in LAYOUTS:
                    raw = json.loads((root / f"acq{acquisition}/{layout}/seed{seed}-w128.jsonl").read_text())
                    assert raw["phase2_hash"] == h.hexdigest()
                    assert raw["config"] == dict(cfg, glrx=rate/cfg["lr"])
                    assert raw["probes"]["0"] == initial and set(raw["probes"]) == set(map(str, STEPS))
                    assert (raw["training_span"],raw["window"],raw["midpoint_cut"],raw["training_rows"]) == (512,128,layout=="split",8)
                    values = []
                    for step in STEPS:
                        flags = raw["probes"][str(step)]["per_fact_ok"]
                        assert len(flags) == 320 and set(flags) <= {"0","1"}
                        correct = sum(flags[i]=="1" for i in learned)
                        values.append(100*correct/len(learned))
                        curves.append(dict(seed=seed, acquisition=acquisition, rate=rate, layout=layout,
                                           step=step, learned=len(learned), correct=correct, retention_pct=values[-1]))
                    average = mean((a+b)/2 for a,b in zip(values, values[1:]))
                    cells[seed, acquisition, rate, layout] = dict(average=average, final=values[-1], web=raw["val_loss"])

    write_csv("observations.csv", curves)
    lines = ["M46 / S09　窗口 128，中点隔断与后续学习率", "",
             "沿用上轮 8 个随机种子、16 个事实学习起点，模型有 1,500,480 个参数。32 个基准分支来自上轮，64 个新分支在 A5000 上完成。逐分支核对了训练文本哈希和初始逐题结果，并核对了检查点文件哈希。每个分支读 524,288 个预测目标。"]
    gains = {}
    for rate in RATES:
        lines.append(f"\n学习率 {rate:g}")
        for metric in ("average","final","web"):
            vals = {layout: [mean(cells[s,a,rate,layout][metric] for a in ACQS) for s in SEEDS] for layout in LAYOUTS}
            diff = [c-b for b,c in zip(vals["split"], vals["continuous"])]
            gains[rate,metric] = diff
            for s,b,c,d in zip(SEEDS, vals["split"], vals["continuous"], diff):
                pairs.append(dict(seed=s, rate=rate, metric=metric, split=b, continuous=c, difference=d))
            label = {"average":"全程平均保留率 (%)", "final":"第 128 步保留率 (%)", "web":"最终网页验证损失（越低越好）"}[metric]
            precision = 4 if metric=="web" else 2
            m,lo,hi=interval(diff)
            lines.append(f"{label}　隔断 {mean(vals['split']):.{precision}f}　连续 {mean(vals['continuous']):.{precision}f}　差 {m:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]　{sum(x>0 for x in diff)}/8 种子差值为正。")
    lines.append("\n全程平均保留率上，两个学习率之间的配对增益差（百分点）")
    for low,high in ((RATES[0],RATES[1]),(RATES[0],RATES[2]),(RATES[1],RATES[2])):
        diff = [b-a for a,b in zip(gains[low,"average"],gains[high,"average"])]
        lines.append(f"{high} 相对 {low}　{estimate(diff)}")
    replicated = all(interval(gains[rate,"average"])[1]>0 for rate in RATES[1:])
    lines.extend(["", f"两个新学习率的 95% 区间下限均大于零的事先判据：{'达到' if replicated else '未达到'}。",
                  "保留率为阅读前已答对的旧题中仍答对的比例。对 17 次测量做梯形积分得到全程平均。先在各个种子内平均两个事实学习起点，再用 8 个种子的配对差计算双侧 95% t 区间。区间按比较单独计算。网页验证损失使用相同的完整窗口验证设置。仅覆盖一个小模型、一份网页语料、合成事实与固定的训练步数。"])
    write_csv("paired-effects.csv", pairs)
    (OUT/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__ == "__main__":
    analyze()
