import csv
import json
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from analyze import interval

arms=("split-none","continuous-none","foreign-none","split-boundary","split-placebo")
values={a:[] for a in arms}
rows=[]
checks=[]
for seed in range(501,509):
    raw=json.loads((here/f"runs/{seed}.json").read_text())
    ref=json.loads((here.parent/f"loss-control/runs/split-none/{seed}.json").read_text())
    for k in ("config","phase2_hash","fed_sha256","val_loss","last_train"):
        assert raw[k]==ref[k],(seed,k)
    for step,a in raw["probes"].items():
        b=ref["probes"][step]
        mismatches=sum(x!=y for x,y in zip(a["per_fact_ok"],b["per_fact_ok"]))
        assert len(a["per_fact_ok"])==len(b["per_fact_ok"])==320
        delta=[abs(x-y) for x,y in zip(a["per_fact_bits"],b["per_fact_bits"])]
        checks.append((mismatches,max(delta),sum(x>1e-8 for x in delta)))
    measures=raw["counter_updates"]
    assert len(measures)==20
    for step in (0,32,64,96):
        group=[r for r in measures if r["step"]==step]
        assert len(group)==5 and len({r["before"] for r in group})==1
    for a in arms:
        rr=[r for r in measures if r["mode"]+"-"+r["omit"]==a]
        assert [r["step"] for r in rr]==[0,32,64,96]
        values[a].append(mean(r["after"]-r["before"] for r in rr))
    rows.extend(dict(seed=seed,**r) for r in measures)
with (here/"updates.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
lines=["在相同权重、相同两套优化器状态、相同读物上更新一次后，原本答对的旧题的答案负对数概率增加值。单位 bit/答案，越低表示这一步越有利于保留。每种子内平均 4 个步骤。以下为 8 个配对种子的平均值。"]
for a in arms: lines.append(f"{a}　{mean(values[a]):+.5f}")
for left,right in (("split-none","continuous-none"),("split-none","foreign-none"),("split-placebo","split-boundary")):
    diff=[x-y for x,y in zip(values[left],values[right])]
    m,lo,hi=interval(diff)
    lines.append(f"{left} 减 {right}　{m:+.5f} [{lo:+.5f},{hi:+.5f}]　正向 {sum(v>0 for v in diff)}/8")
bad=sum(r[0] for r in checks)
largest=max(r[1] for r in checks)
nchanged=sum(r[2] for r in checks)
lines.append(f"与无回放的隔断轨迹相比，{len(checks)*320} 次逐题正误比对中有 {bad} 项不同。保留到小数点后两位的逐题比特值有 {nchanged} 项不同，最大偏差 {largest:.3f} bit。最终网页损失、最终训练损失与训练数据哈希一致。单步回放只覆盖所选轨迹的四个时点。")
assert bad==0 and largest < .010001, (bad, largest)
(here/"RESULTS.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
