from pathlib import Path

import numpy as np
from scipy.stats import t

from score_natural import HERE, interval, measures, output_csv, read


def main():
    rows = []
    summary = []
    audit = []
    for cut, first in ((320,8401), (192,8501)):
        group = []
        for s in range(first, first+8):
            base = read(HERE / "runs" / f"{s}-320-b{cut}-d-1.json")
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"])) == "1")
            original = measures(base, ids, 128)
            row = dict(seed=s, cut=cut, questions=len(ids))
            expected = None
            for length in ("single", "accum"):
                for d in (0,8):
                    source = read(HERE/"equal"/f"{s}-{length}-d{d}.json")
                    score = measures(source, ids, 128)
                    assert source["batch_hashes"] == base["batch_hashes"] and source["probes"]["0"] == base["probes"]["0"]
                    trace = source["trace"]
                    target = trace[0]["target"]
                    if expected is None:
                        expected = target
                    assert expected == target and len(trace) == 128 and trace[0]["actual"] == 0
                    error = max(abs(r["actual"]/target-1) for r in trace[1:])
                    assert error < .0001
                    audit.append(error)
                    k = f"{length}_{d}"
                    row[k] = score[0]-original[0]
                    row[k+"_bits"] = original[1]-score[1]
                    row[k+"_web"] = source["web"]["128"]-base["web"]["128"]
                row[length+"_gap"] = row[length+"_0"] - row[length+"_8"]
            row["interaction"] = row["accum_gap"] - row["single_gap"]
            rows.append(row)
            group.append(row)
        for k in ("accum_gap","single_gap","interaction","accum_0","accum_8","single_0","single_8","accum_0_web","accum_8_web"):
            confidence = .975 if k in ("single_gap","interaction") else .95
            a = np.array([r[k] for r in group])
            m = a.mean()
            width = t.ppf((1+confidence)/2,7) * a.std(ddof=1)/np.sqrt(8)
            summary.append(dict(cut=cut, metric=k, mean=m, lo=m-width, hi=m+width, ci=confidence,
                                positive=int((a>0).sum())))
    output_csv(HERE/"equal-paired.csv", rows)
    output_csv(HERE/"equal-summary.csv", summary)
    labels = dict(accum_gap="累积方向的前八减随后八",single_gap="单步方向的前八减随后八",interaction="累积与单步的差中之差",
                  accum_0="累积前八减隔断",accum_8="累积随后八减隔断",single_0="单步前八减隔断",single_8="单步随后八减隔断")
    lines = ["# 在完整训练中只改变等长 V 位移的方向", "", "全新模型和事实。每个分支第 2–128 步都真正施加等长权重变化。各组的其他参数随后自由演化。主指标为训练期间每百道已会旧题的平均正确题数。", "",
             "|切口|比较|均值，道/百题|配对区间|正向种子|", "|---:|---|---:|---|---:|"]
    for r in summary:
        if r["metric"] in labels:
            lines.append(f"|{r['cut']}|{labels[r['metric']]}|{r['mean']:.3f}|{r['ci']*100:g}% [{r['lo']:.3f}, {r['hi']:.3f}]|{r['positive']}/8|")
    lines += ["",f"64 条等幅干预，最大相对幅度误差 {max(audit):.2g}。网页损失在逐种子数据中，未设网页非劣效界限。","",
              "[全程干预事前方案](DIRECTION-PLAN.md) · [逐种子结果](equal-paired.csv) · [自然分支对照](NATURAL.md)"]
    (HERE/"EQUAL.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
