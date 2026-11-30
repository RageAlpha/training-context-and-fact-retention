"""Score the three matched arms, with paired uncertainty across model seeds."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prospective"))
from score_natural import interval, measures, output_csv, read


def fraction(numer, denom):
    n = len(numer)
    if interval(denom)[1] <= 0:
        return None
    mn, md = np.mean(numer), np.mean(denom)
    cov = np.cov(numer, denom) / n
    q = t.ppf(.975, n - 1) ** 2
    a = md**2 - q * cov[1, 1]
    b = -2 * (mn * md - q * cov[0, 1])
    c = mn**2 - q * cov[0, 0]
    roots = np.roots([a, b, c])
    assert a > 0 and np.isreal(roots).all()
    return np.array([mn / md, min(roots), max(roots)]) * 100


def endpoint(raw, ids):
    correct = np.array(list(raw["probes"]["128"]["per_fact_ok"]))
    return 100 * (correct[ids] == "1").mean()


def main():
    rows, summaries = [], []
    lines = ["# 第一层 V 能挽回多少额外遗忘", "",
        "每个切口使用八个独立模型起点，每个起点配对三种训练条件。主指标为起点已会的每百道旧题，在随后 128 步训练中平均答对的题数。", "",
        "|切口位置|隔断|连读|只换 V|隔断多忘的题数（95% 区间）|V 挽回的题数（95% 区间）|挽回比例（95% 区间）|",
        "|---:|---:|---:|---:|---|---|---|"]
    for cut, first in ((320, 8401), (192, 8501)):
        batch = []
        for seed in range(first, first + 8):
            raw = {arm: read(HERE / "runs" / f"{seed}-{arm}.json") for arm in ("cut", "open", "v")}
            ref = raw["cut"]
            ids = np.flatnonzero(np.array(list(ref["probes"]["0"]["per_fact_ok"])) == "1")
            row = dict(cut=cut, seed=seed, questions=len(ids))
            for arm, record in raw.items():
                assert (record["seed"], record["cut"], record["arm"], record["steps"]) == (seed, cut, arm, 128)
                assert record["checkpoint"] == ref["checkpoint"] and record["probes"]["0"] == ref["probes"]["0"]
                assert len(record["probes"]) == len(record["web"]) == 17
                assert record["batch_hashes"] == ref["batch_hashes"] and len(record["batch_hashes"]) == 128
                assert record["forwards"] == (256 if arm == "v" else 128)
                assert len(record["swaps"]) == (128 if arm == "v" else 0)
                row[arm], row[arm + "_bits"] = measures(record, ids, 128)
                row[arm + "_end"] = endpoint(record, ids)
                row[arm + "_web_end"] = record["web"]["128"]
            for suffix in ("", "_end", "_bits", "_web_end"):
                for key, arm in (("D", "open"), ("N", "v")):
                    row[key + suffix] = row[arm + suffix] - row["cut" + suffix]
            rows.append(row)
            batch.append(row)
        col = lambda k: np.array([r[k] for r in batch])
        stats = {k: interval(col(k)) for k in ("D", "N")}
        ratio = fraction(col("N"), col("D"))
        for name in ("cut", "open", "v", "D", "N", "D_end", "N_end", "D_bits", "N_bits", "D_web_end", "N_web_end"):
            mean, lo, hi = interval(col(name))
            summaries.append(dict(cut=cut, measure=name, mean=mean, lower=lo, upper=hi))
        if ratio is not None:
            summaries.append(dict(cut=cut, measure="percent_recovered", mean=ratio[0], lower=ratio[1], upper=ratio[2]))
        fmt = lambda s: f"{s[0]:.2f}（{s[1]:.2f} 至 {s[2]:.2f}）"
        ratio_text = fmt(ratio) + "%" if ratio is not None else "分母不稳定"
        lines.append(f"|{cut}|{col('cut').mean():.2f}|{col('open').mean():.2f}|{col('v').mean():.2f}|{fmt(stats['D'])}|{fmt(stats['N'])}|{ratio_text}|")
    output_csv(HERE / "paired.csv", rows)
    output_csv(HERE / "summary.csv", summaries)
    lines += ["", "比例以两项配对差值的批次均值相除，并用配对 Fieller 区间表示不确定性。分母的配对 95% 区间下限须大于零。切口位置与种子批次一同改变，两行不能单独用来比较切口位置的作用。",
        "", "测验包含虚构人物事实。只换 V 表示每步沿用隔断训练结果，并将第一层 V 的权重及优化器动量换成同一步连读更新的结果。该比例衡量这项干预能恢复的额外损失。", "",
        "[事前方案](PLAN.md) · [逐模型结果](paired.csv) · [主指标和辅助指标](summary.csv)"]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

