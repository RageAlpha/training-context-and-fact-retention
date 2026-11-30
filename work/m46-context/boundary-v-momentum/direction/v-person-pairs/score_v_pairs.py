"""Score matched person-answer preferences and double-correct rates across seeds."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "person-answer"))
from pairs import summarize
from score import area, save
sys.path.insert(0, str(HERE.parent / "prospective"))
from score_natural import interval

STEPS = np.arange(0, 129, 8)
ARMS = ("cut", "v", "open", "reverse")
LABEL = {"binding": "人物对应分（bit）", "double_correct": "两人都选对（百分点）",
         "divergence": "首个不同词元的对应分（bit）"}


def main():
    rows, results = [], []
    max_delta = np.zeros(2)
    for seed in (*range(8401, 8409), *range(8501, 8509)):
        cut = 320 if seed < 8500 else 192
        row = dict(seed=seed, cut=cut)
        for arm in ARMS:
            path = HERE / "runs" / f"{seed}-{arm}.json"
            raw = json.loads(path.read_text())
            assert (raw["seed"], raw["cut"], raw["arm"]) == (seed, cut, arm)
            max_delta = np.maximum(max_delta, np.abs(raw["replay_delta"]))
            signature = (raw["checkpoint"], raw["batch_hashes"], raw["probes"]["0"])
            with np.load(path.with_suffix(".npz")) as a:
                full, div, pairs = a["full"], a["divergence"], a["pairs"]
                np.testing.assert_array_equal(a["steps"], STEPS)
                assert full.shape == div.shape == (17, len(pairs), 4)
                assert np.isfinite(full).all() and np.isfinite(div).all()
                if arm == "cut":
                    reference = signature
                    expected_pairs, initial, initial_div = pairs, full[0], div[0]
                    row.update(pairs=len(pairs), eligible=raw["eligible"])
                assert signature == reference and len(pairs) == raw["pairs"] and row["eligible"] == raw["eligible"]
                np.testing.assert_array_equal(pairs, expected_pairs)
                np.testing.assert_allclose(full[0], initial, rtol=0, atol=1e-5)
                np.testing.assert_allclose(div[0], initial_div, rtol=0, atol=1e-5)
                curves = {str(s): summarize(f, d) for s, f, d in zip(STEPS, full, div)}
            for key in curves["0"]:
                row[f"{arm}_{key}"] = area(curves, key)
        for name, arm, ref in (("forward", "v", "cut"), ("backward", "reverse", "open")):
            for key in curves["0"]:
                row[f"{name}_{key}"] = row[f"{arm}_{key}"] - row[f"{ref}_{key}"]
            assert np.isclose(row[f"{name}_binding"], row[f"{name}_gold"] - row[f"{name}_swapped"])
        rows.append(row)
    lines = ["# 完整正反向 V 更新与人物答案配对", "",
             "每个模型内将同一属性的两个人物和他们原本答对的答案互换。每个人物都有两个候选答案。对应分衡量模型对正确配对相对互换配对的偏好；双人正确率要求两个人物各自选对。结果为全程 17 个测点的梯形平均。", "",
             "|切口|调整方向|指标|自身对照|干预后|平均变化|配对 95% 区间|符合预期方向的模型|",
             "|---:|---|---|---:|---:|---:|---:|---:|"]
    for cut in (320, 192):
        group = [r for r in rows if r["cut"] == cut]
        for name, arm, ref, sign in (("forward", "v", "cut", 1), ("backward", "reverse", "open", -1)):
            for key in ("binding", "double_correct", "divergence", "gold", "swapped"):
                vals = np.array([r[f"{name}_{key}"] for r in group])
                mu, lo, hi = interval(vals)
                before, after = [np.mean([r[a+"_"+key] for r in group]) for a in (ref, arm)]
                count = int((sign*vals > 0).sum())
                results.append(dict(cut=cut, direction=name, metric=key, baseline=before, treated=after,
                                    change=mu, lower=lo, upper=hi, same_direction=count))
                if key in LABEL:
                    title = "正向" if sign == 1 else "反向"
                    lines.append(f"|{cut}|{title}|{LABEL[key]}|{before:.3f}|{after:.3f}|{mu:+.3f}|{lo:+.3f} 至 {hi:+.3f}|{count}/8|")
    assert len(rows) == 16 and np.all(max_delta <= [.25, .025])
    save(HERE / "paired.csv", rows)
    save(HERE / "summary.csv", results)
    lines += ["", f"共 16 个模型，64 条回放；合计 {sum(r['pairs'] for r in rows):,} 个人物题对，同一模型内题对共享人物。区间按独立模型计算，每批八个。原旧题回放最大全程偏差为 {max_delta[0]:.4f} 道/百题和 {max_delta[1]:.5f} bit/题。", "",
              "按预设规则，两个批次中正向区间下限都大于零、反向区间上限都小于零才算通过双向检验。"]
    for key in ("binding", "double_correct"):
        checks = [r for r in results if r["metric"] == key]
        passed = all(r["lower"] > 0 if r["direction"] == "forward" else r["upper"] < 0 for r in checks)
        lines.append(f"{LABEL[key]}{'通过' if passed else '未通过'}双向检验。")
    lines += ["", "正向的对照是全隔断，反向的对照是正常连读。原问法和固定候选下的人物配对能抵消给任一完整答案统一加分的影响。", "",
              "[事前方案](PLAN.md) · [逐模型数据](paired.csv) · [区间与完整指标](summary.csv)"]
    (HERE / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
