"""Paired estimates across model seeds, with unchanged people and candidate answers."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "v-person-pairs"
sys.path.insert(0, str(PRIOR))
from score_v_pairs import ARMS, STEPS, area, interval, save, summarize

ATTRS = ("city", "university", "major", "employer", "year")
METRICS = ("binding", "double_correct")
LABELS = ("人物对应分（bit）", "两人都选对（百分点）")


def main():
    with (PRIOR / "paired.csv").open() as f:
        previous = {int(row["seed"]): row for row in csv.DictReader(f)}
    rows, summary, attributes = [], [], []
    for seed, prior in previous.items():
        cut = int(prior["cut"])
        row = dict(seed=seed, cut=cut, pairs=int(prior["pairs"]))
        by_attr = [dict(seed=seed, cut=cut, attribute=attr) for attr in ATTRS]
        for arm in ARMS:
            file = f"{seed}-{arm}"
            old = json.loads((PRIOR / "runs" / (file+".json")).read_text())
            raw = json.loads((HERE / "runs" / (file+".json")).read_text())
            for k in ("batch_hashes", "checkpoint", "seed", "cut", "arm", "steps", "pairs", "eligible"):
                assert old[k] == raw[k]
            assert raw["probes"]["0"] == old["probes"]["0"]
            assert np.all(np.abs(raw["replay_delta"]) <= [.25,.025])
            with np.load(HERE / "runs" / (file+".npz")) as new, np.load(PRIOR / "runs" / (file+".npz")) as ref:
                full, div, pairs = new["full"], new["divergence"], new["pairs"]
                np.testing.assert_array_equal(pairs, ref["pairs"])
                np.testing.assert_array_equal(new["steps"], STEPS)
                assert full.shape == div.shape == (17, row["pairs"], 4)
                assert np.isfinite(full).all() and np.isfinite(div).all()
                if arm == "cut":
                    initial = full[0]
                    row["new_initial"] = summarize(initial, div[0])["double_correct"]
                    row["old_initial"] = summarize(ref["full"][0], ref["divergence"][0])["double_correct"]
                np.testing.assert_allclose(initial, full[0], rtol=0, atol=1e-5)
                assert not np.allclose(initial, ref["full"][0])
                for target, select in [(row, slice(None))] + [(r, pairs[:,0]%5==i) for i,r in enumerate(by_attr)]:
                    if not isinstance(select, slice) and not select.any():
                        continue
                    curve = {str(s):summarize(f[select], d[select]) for s,f,d in zip(STEPS, full, div)}
                    for k in METRICS:
                        target[f"{arm}_{k}"] = area(curve, k)
        for name, active, control in (("forward", "v", "cut"), ("reverse", "reverse", "open")):
            for k in METRICS:
                key = name+"_"+k
                row[key] = row[active+"_"+k] - row[control+"_"+k]
                old_key = ("backward" if name=="reverse" else name)+"_"+k
                row["change_"+key] = row[key]-float(prior[old_key])
                for target in by_attr:
                    if active+"_"+k in target:
                        target[key] = target[active+"_"+k]-target[control+"_"+k]
        rows.append(row)
        attributes.extend(r for r in by_attr if "forward_binding" in r)
    assert len(rows)==16 and sum(r["pairs"] for r in rows)==9980
    save(HERE/"paired.csv", rows)
    save(HERE/"attributes.csv", attributes)
    lines = ["# 换个问法，第一层 V 能否继续帮助人物配对", "",
             "保留相同的 16 个模型、9,980 个题对和两个候选答案，每个属性预先固定一条改写。64 条训练回放均已核查。区间以模型为统计单位，每批八个。表中效应为训练期间平均。", "",
             "|切口|干预|指标|原问法效应|改写效应（95% 区间）|改写减原问法（95% 区间）|符合预期方向的模型|",
             "|---:|---|---|---:|---:|---:|---:|"]
    fmt = lambda s: f"{s[0]:+.3f}（{s[1]:+.3f} 至 {s[2]:+.3f}）"
    for cut in (320,192):
        group = [r for r in rows if r["cut"]==cut]
        assert len(group)==8
        for name, label, sign in (("forward","正向",1),("reverse","反向",-1)):
            for k, title in zip(METRICS,LABELS):
                key = name+"_"+k
                vals = np.array([r[key] for r in group])
                eff = interval(vals)
                delta = interval([r["change_"+key] for r in group])
                n = int((vals*sign>0).sum())
                summary.append(dict(cut=cut,direction=name,metric=k,mean=eff[0],lo=eff[1],hi=eff[2],
                                    delta=delta[0],delta_lo=delta[1],delta_hi=delta[2],expected=n))
                lines.append(f"|{cut}|{label}|{title}|{eff[0]-delta[0]:+.3f}|{fmt(eff)}|{fmt(delta)}|{n}/8|")
    save(HERE/"summary.csv",summary)
    for k, title in zip(METRICS,LABELS):
        comparisons = [r for r in summary if r["metric"]==k]
        passed = all(r["lo"]>0 if r["direction"]=="forward" else r["hi"]<0 for r in comparisons)
        lines.extend(["", f"{title}{'通过' if passed else '未通过'}事前规定的两批双向检验。"])
    initial = [np.mean([r[k] for r in rows]) for k in ("old_initial","new_initial")]
    lines.extend(["",f"训练开始前，两个候选中两人均选对的比例平均为原问法 {initial[0]:.2f}%、改写 {initial[1]:.2f}%。题对按原问法入选，没有按改写表现过滤。改写仅用于只读评测。", "",
                  "[事前方案与五个英文改写](PLAN.md) · [逐模型](paired.csv) · [区间](summary.csv) · [按属性](attributes.csv)"])
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
