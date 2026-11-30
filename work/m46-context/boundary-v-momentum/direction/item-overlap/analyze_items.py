"""Compare forward-selected questions with controls matched on attribute and initial bits."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "prospective"))
from score_natural import interval, output_csv

STEPS = range(0, 129, 8)


def groups(ids, bits, target):
    for attr in range(5):
        subset = ids[ids % 5 == attr]
        if len(subset) < 2:
            continue
        ordered = subset[np.argsort(bits[subset], kind="stable")]
        count = max(1, int(np.floor(len(ordered) / target + 0.5)))
        # Ensure that every block has a comparison item.
        yield from np.array_split(ordered, min(count, len(ordered) // 2))


def top_weights(scores):
    mass = len(scores) / 4
    boundary = np.sort(scores)[-int(np.ceil(mass))]
    above, tied = scores > boundary, scores == boundary
    weights = above.astype(float) + tied * ((mass - above.sum()) / tied.sum())
    assert np.isclose(weights.sum(), mass) and np.all((0 <= weights) & (weights <= 1))
    return weights


def mean_time(values):
    return ((values[1:] + values[:-1]) / 2).mean(axis=0)


def compare(ids, bits, forward, reverse, target, audit=None):
    numerator = np.zeros(4)
    n = 0
    for group_number, subset in enumerate(groups(ids, bits, target)):
        weights = top_weights(forward[subset])
        for j, w in enumerate((weights, 1 - weights)):
            numerator[j] += len(subset) * np.average(reverse[subset], weights=w)
            numerator[2+j] += len(subset) * np.average(bits[subset], weights=w)
        if audit is not None:
            for idx, w in zip(subset, weights):
                audit.append(dict(item=int(idx), block=group_number, attribute=int(idx % 5),
                                  bits=bits[idx], forward=forward[idx], reverse=reverse[idx], top_weight=w))
        n += len(subset)
    high, other, high_bits, other_bits = numerator / n
    return dict(n=n, high=high, other=other, difference=high-other, bits_difference=high_bits-other_bits)


def main():
    with (BASE / "v-reverse" / "paired.csv").open() as f:
        previous = {int(row["seed"]): row for row in csv.DictReader(f)}
    results, items, summaries = [], [], []
    for seed in (*range(8401, 8409), *range(8501, 8509)):
        cut = 320 if seed < 8500 else 192
        outcomes = {}
        for arm in ("open", "cut", "v", "reverse"):
            root = BASE / ("v-reverse" if arm == "reverse" else "v-recovery")
            r = json.loads((root / "runs" / f"{seed}-{arm}.json").read_text())
            assert (r["seed"], r["cut"], r["steps"], r["arm"]) == (seed, cut, 128, arm)
            signature = (r["checkpoint"], r["batch_hashes"], r["probes"]["0"])
            if arm == "open":
                ref = signature
            assert signature == ref and set(r["probes"]) == {str(t) for t in STEPS}
            flags = [r["probes"][str(t)]["per_fact_ok"] for t in STEPS]
            assert all(set(s) <= {"0", "1"} and len(s) == len(flags[0]) for s in flags)
            outcomes[arm] = 100 * (np.array([list(s) for s in flags]) == "1")
        ids = np.flatnonzero(outcomes["open"][0])
        bits = np.array(ref[2]["per_fact_bits"])
        assert len(bits) == outcomes["open"].shape[1] and np.isfinite(bits).all()
        forward = outcomes["v"] - outcomes["cut"]
        reverse = outcomes["open"] - outcomes["reverse"]
        f, r = mean_time(forward), mean_time(reverse)
        assert len(ids) == int(previous[seed]["questions"])
        assert np.isclose(f[ids].mean(), float(previous[seed]["rescue"]))
        assert np.isclose(r[ids].mean(), float(previous[seed]["loss"]))
        audit = []
        for name, a, b, target in (("primary", f, r, 4), ("closer", f, r, 2),
                                   ("split", mean_time(forward[:9]), mean_time(reverse[9:]), 4)):
            values = compare(ids, bits, a, b, target, audit if name == "primary" else None)
            results.append(dict(seed=seed, cut=cut, method=name, eligible=len(ids), **values))
        assert len({row["item"] for row in audit}) == len(audit)
        items.extend(dict(seed=seed, **row) for row in audit)
    output_csv(HERE / "models.csv", results)
    output_csv(HERE / "items.csv", items)
    lines = ["# 正向获益较多的题，在反向调整时是否损失更多", "",
             "使用 16 个既有模型的四条轨迹。每个模型内先匹配题目属性和起点难度，再按正向收益选择前四分之一。下表为反向干预使答对率下降的百分点，按模型等权；括号内为跨模型差值的 95% 区间。", "",
             "|切口|比较方法|正向收益前四分之一|其余匹配题|两组相差|正向模型数|",
             "|---:|---|---:|---:|---:|---:|"]
    for cut in (320, 192):
        for method, label in (("primary", "约四题一组"), ("closer", "约两题一组"), ("split", "前半程选题，后半程检验")):
            cohort = [row for row in results if row["cut"] == cut and row["method"] == method]
            assert len(cohort) == 8
            vals = np.array([row["difference"] for row in cohort])
            mu, lo, hi = interval(vals)
            high, other, bits_diff = [np.mean([row[key] for row in cohort]) for key in ("high", "other", "bits_difference")]
            lines.append(f"|{cut}|{label}|{high:.2f}|{other:.2f}|{mu:.2f}（{lo:.2f} 至 {hi:.2f}）|{sum(vals>0)}/8|")
            summaries.append(dict(cut=cut, method=method, high=high, other=other, difference=mu,
                                  lower=lo, upper=hi, positive=int(sum(vals>0)), bits_difference=bits_diff))
    tested = sum(row["eligible"] for row in results if row["method"] == "primary")
    lines += ["", f"共有 {tested} 道起点已掌握的模型内题目记录，主分析实际匹配 {len(items)} 道。正反向逐题分数均已复现前轮各模型的总分差。每个模型对应一个统计单位，17 个测点用于计算全程表现。两组起点正确答案损失的平均差见汇总表。", "",
              "这里衡量的是相同题目受影响的倾向。共同答案、题目在旧训练中的出现频率等因素也可能使某些题更敏感。", "",
              "[事前方案](PLAN.md) · [逐模型](models.csv) · [逐题与匹配权重](items.csv) · [汇总](summary.csv)"]
    output_csv(HERE / "summary.csv", summaries)
    (HERE / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
