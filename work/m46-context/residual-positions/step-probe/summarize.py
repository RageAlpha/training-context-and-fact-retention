import json
from math import factorial
from pathlib import Path
import sys
from statistics import mean

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from stats import OLD, stats, write_csv
names={1:"注意力投影",2:"前馈网络",4:"其余参数"}
parts={g:[] for g in (0,1,2,4)}
rows=[]
ok_mismatch=0
worst_bits=0.0
for s in range(501,509):
    raw=json.loads((here/f"runs/{s}.json").read_text())
    ref=json.loads((OLD/f"runs/split-boundary/{s}.json").read_text())
    assert raw["probes"]["0"]==ref["probes"]["0"] and raw["config"]==ref["config"]
    assert raw["phase2_hash"]==ref["phase2_hash"] and raw["fed_sha256"]==ref["fed_sha256"]
    for k,pr in raw["probes"].items():
        rp=ref["probes"][k]
        ok_mismatch+=sum(a!=b for a,b in zip(pr["per_fact_ok"],rp["per_fact_ok"]))
        worst_bits=max(worst_bits,max(abs(a-b) for a,b in zip(pr["per_fact_bits"],rp["per_fact_bits"])))
    assert set(raw["groups"].values())=={1,2,4}
    local={key:[] for key in parts}
    for j in range(0,128,16):
        points={r["mask"]:r["bits"] for r in raw["swaps"] if r["step"]==j}
        assert set(points)==set(range(8))
        total=points[0]-points[7]
        contributions={}
        for bit in names:
            terms=[]
            for subset in range(8):
                if subset & bit: continue
                n=subset.bit_count()
                weight=factorial(n)*factorial(2-n)/factorial(3)
                terms.append(weight*(points[subset]-points[subset|bit]))
            contributions[bit]=sum(terms)
        assert abs(total-sum(contributions.values()))<1e-10
        local[0].append(total)
        for bit in names:local[bit].append(contributions[bit])
        rows.append(dict(seed=s,step=j,total=total,attention=contributions[1],feedforward=contributions[2],other=contributions[4]))
    for bit in parts: parts[bit].append(mean(local[bit]))
lines=["同权重同优化器同一批词，略过头8个目标，真实/隔断二选一更新。正值代表使用连续条件更新后正确旧答案损失更低（bit/答案）。8个时点先在种子内平均，再用8个种子的配对95% t区间。"]
for g,v in parts.items():
    m,l,h=stats(v)
    lines.append(f"{names.get(g,'整次更新')}　{m:+.6f} [{l:+.6f}, {h:+.6f}]，{sum(x>0 for x in v)}/8 为正")
lines.append(f"回放与原训练的 43520 个逐题正误相差 {ok_mismatch} 项；保留两位的逐题答案比特最大偏差 {worst_bits:.3f}。各组之和等于总值是分解的数学性质。这些均值只测原种子隔断轨迹上抽查的一步效果。")
write_csv(here/"paired-steps.csv",rows)
(here/"RESULTS.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
