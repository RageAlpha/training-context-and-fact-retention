"""Summarize prespecified direction contrasts using models as independent units."""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def interval(values):
    values = np.asarray(values)
    avg = values.mean()
    width = t.ppf(.9875, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))
    return avg, avg - width, avg + width


def main():
    summary = []
    rows = []
    for first in (7301, 6201):
        means = {name: [] for name in ("single", "accum")}
        for seed in range(first, first+8):
            raw = json.loads((HERE / "runs" / f"{seed}-probes.json").read_text())
            for length in means:
                front, later = [[r["half"] for r in raw["rows"] if r["length"] == length and r["group"] == g]
                                for g in ("front", "next")]
                assert len(front) == len(later) == 5
                delta = np.mean(front) - np.mean(later)
                means[length].append(delta)
                rows.append(dict(seed=seed, cut=raw["cut"], history=length, front=np.mean(front),
                                 next=np.mean(later), difference=delta))
        for length, vals in means.items():
            summary.append(dict(cut=raw["cut"], history=length, n=len(vals), positive=int((np.array(vals)>0).sum()),
                                **dict(zip(("mean", "low", "high"), interval(vals)))))
    with (HERE / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    table = ["|切口|V 的方向来自哪一步|前八减随后八，bit/题|97.5% 区间|正向种子|",
             "|---:|---|---:|---|---:|"]
    for s in summary:
        title = {"single":"上一步", "accum":"此前各步累积"}[s["history"]]
        table.append(f"|{s['cut']}|{title}|{s['mean']:.6f}|{s['low']:.6f} 至 {s['high']:.6f}|{s['positive']}/8|")
    replay = [json.loads(p.read_text())["replay_difference"] for p in (HERE / "runs").glob("*-probes.json")]
    assert len(replay) == 16
    slopes = [r for f in (HERE/"runs").glob("*-probes.json") for r in json.loads(f.read_text())["rows"]]
    slope_error = max(abs(r["half"]-r["slope"]) for r in slopes)
    artifacts = ["# 等幅改变第一层 V 后的旧答案反应", "",
                 "16 个已有模型，两个八模型批次，各重放 128 步。在 5 个相同训练状态做配对测试。两种方向分别来自切口后前八或随后八次猜词。每次让实际 V 权重临时沿相应方向正反移动其长度的千分之一，然后恢复。分数越高，表示原来就答对的旧题，其正确答案更受该方向支持。", "",
                 *table, "", "每个模型内先对五个时间点取平均；区间跨模型计算。每个测点直接测权重变化造成的即时正确答案对数概率变化。它既不是答对的题数，也不是干预后长期训练的成绩。两批使用不同人物模型、网页和切口，但各批自然保留率历史结果已知。", "",
                 "与历史隔断轨迹的最大全程回放差为 %.6f 道/百题、%.6f bit/题。" % tuple(np.abs(replay).max(axis=0)), "",
                 f"320 次正反有限差分与同状态自动微分给出的最大偏差为 {slope_error:.2g} bit/题。", "",
                 "[事前方案](PLAN.md) · [逐种子对比](paired.csv)"]
    (HERE / "RESULTS.md").write_text("\n".join(artifacts)+"\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
