from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "moved-cut"))
from design import measures, read, output_csv


def interval(a):
    a = np.asarray(a)
    mean = a.mean()
    width = t.ppf(.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a))
    return mean, mean-width, mean+width


def main():
    rows = []
    summaries = []
    lines = ["# 全新人物与网页上的旧题保留", "",
             "每个数据批次有八个全新模型。训练输入和起点在同一模型的四个分支间相同。全程成绩为起点已正确事实的 17 次测量的梯形平均，单位为道/百题。", "",
             "|切口|比较|平均差|配对 95% 区间|正向种子|", "|---:|---|---:|---|---:|"]
    for cut, first in ((320, 8401), (192, 8501)):
        batch = []
        for seed in range(first, first+8):
            raw = {d: read(HERE / "runs" / f"{seed}-320-b{cut}-d{d}.json") for d in (-1, 0, 8, 64)}
            assert all(r["steps"] == 128 and r["probes"]["0"] == raw[-1]["probes"]["0"] and r["batch_hashes"] == raw[-1]["batch_hashes"] for r in raw.values())
            ids = np.flatnonzero(np.array(list(raw[-1]["probes"]["0"]["per_fact_ok"])) == "1")
            score = {d:measures(r, ids, 128) for d,r in raw.items()}
            row = dict(seed=seed, cut=cut, questions=len(ids))
            for d, tag in ((0,"front"), (8,"next"), (64,"far")):
                row[tag] = score[d][0]-score[-1][0]
                row[tag+"_bits"] = score[-1][1]-score[d][1]
                row[tag+"_web_end"] = raw[d]["web"]["128"]-raw[-1]["web"]["128"]
            row.update(front_far=row["front"]-row["far"], front_next=row["front"]-row["next"])
            rows.append(row)
            batch.append(row)
        for name, title in (("front_far","前八减远八"),("front_next","前八减随后八"),("front","前八减隔断"),("next","随后八减隔断"),("far","远八减隔断")):
            vals = np.array([r[name] for r in batch])
            mean, lo, hi = interval(vals)
            lines.append(f"|{cut}|{title}|{mean:.3f}|{lo:.3f} 至 {hi:.3f}|{(vals>0).sum()}/8|")
            summaries.append(dict(cut=cut, contrast=name, mean=mean, lower=lo, upper=hi))
    output_csv(HERE / "natural-paired.csv", rows)
    output_csv(HERE / "natural-summary.csv", summaries)
    with (HERE/"schedules.csv").open() as f:
        docs = sum(int(r["docs"]) for r in csv.DictReader(f))
    lines += ["", f"共 16 个独立起点、64 条继续训练、{docs} 篇不重复的训练网页。所有模型仍属于同一架构，文本来自同一 FineWeb-Edu 分片。补充对比报告描述性区间。", "",
              "[方案](PLAN.md) · [逐种子数据与网页损失](natural-paired.csv)"]
    (HERE / "NATURAL.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines), flush=True)
    core = [r for r in summaries if r["contrast"] == "front_far"]
    if all(r["mean"] < 0 for r in core) or all(r["lower"] >= -.5 and r["upper"] <= .5 for r in core):
        raise SystemExit("达到事前复议条件，停止新分支")


if __name__ == "__main__":
    main()
