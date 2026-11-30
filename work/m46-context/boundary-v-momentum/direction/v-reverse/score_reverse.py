"""Use seeds as paired units; compare the reverse and forward V interventions."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "v-recovery"
sys.path.insert(0, str(PREVIOUS))
from score import endpoint, fraction, interval, measures, output_csv, read


def display(values):
    return f"{values[0]:.2f}（{values[1]:.2f} 至 {values[2]:.2f}）"


def main():
    rows, summaries = [], []
    lines = ["# 正常看前文时，第一层 V 更新影响多少旧题", "",
             "共 16 个模型起点。每个模型新增一条反向训练，与前轮同起点、同网页顺序的三个条件配对。数值以原本答对的每百道人物题计，取 128 步训练期间的平均。括号内为按模型配对的 95% 区间。", "",
             "|切口|正常连读|连读但 V 取隔断更新|反向少答对几道|上轮正向救回几道|反向损失减正向挽回|反向损失占连读优势（%）|少答对的模型|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cut, first in ((320, 8401), (192, 8501)):
        batch = []
        for seed in range(first, first + 8):
            records = {a: read(PREVIOUS / "runs" / f"{seed}-{a}.json") for a in ("cut", "open", "v")}
            records["reverse"] = read(HERE / "runs" / f"{seed}-reverse.json")
            baseline = records["open"]
            ids = np.flatnonzero(np.array(list(baseline["probes"]["0"]["per_fact_ok"])) == "1")
            row = dict(seed=seed, cut=cut, questions=len(ids))
            for arm, r in records.items():
                assert (r["seed"], r["arm"], r["steps"], r["cut"]) == (seed, arm, 128, cut)
                assert r["checkpoint"] == baseline["checkpoint"] and r["batch_hashes"] == baseline["batch_hashes"]
                assert r["probes"]["0"] == baseline["probes"]["0"]
                assert set(r["probes"]) == set(r["web"]) == {str(i) for i in range(0, 129, 8)}
                row[arm], row[arm + "_bits"] = measures(r, ids, 128)
                row[arm + "_end"] = endpoint(r, ids)
                row[arm + "_web"] = r["web"]["128"]
            for suffix in ("", "_bits", "_end", "_web"):
                row["loss" + suffix] = row["open" + suffix] - row["reverse" + suffix]
            row["benefit"] = row["open"] - row["cut"]
            row["rescue"] = row["v"] - row["cut"]
            row["difference"] = row["loss"] - row["rescue"]
            rows.append(row)
            batch.append(row)
        def column(key):
            return np.array([r[key] for r in batch])
        means = {}
        for key in ("loss", "benefit", "rescue", "difference", "loss_end", "loss_bits", "loss_web"):
            means[key] = interval(column(key))
            mean, low, high = means[key]
            summaries.append(dict(cut=cut, metric=key, mean=mean, lower=low, upper=high))
        percent = fraction(column("loss"), column("benefit"))
        percent_text = "分母不稳定"
        if percent is not None:
            percent_text = display(percent)
            summaries.append(dict(cut=cut, metric="percent", mean=percent[0], lower=percent[1], upper=percent[2]))
        lines.append(f"|{cut}|{column('open').mean():.2f}|{column('reverse').mean():.2f}|{display(means['loss'])}|{display(means['rescue'])}|{display(means['difference'])}|{percent_text}|{sum(column('loss') > 0)}/8|")
    lines += ["", "每一步都核对了连读与隔断的真实掩码、参与训练的词元、第一层 V 权重与动量的交换。两次干预各自从其当前状态继续训练。比例分母为正常连读相对全隔断的平均成绩优势，区间用配对 Fieller 方法计算。结论适用于本次三层模型及虚构人物题。", "",
              "[实验方案](PLAN.md) · [逐模型成绩](paired.csv) · [完整区间](summary.csv) · [正向实验](../v-recovery/RESULTS.md)"]
    output_csv(HERE / "paired.csv", rows)
    output_csv(HERE / "summary.csv", summaries)
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
