import csv
import hashlib
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"parameter-groups"))
from analyze_groups import read, diagonal, trunk, fmt, interval, arrays

SEEDS=range(1901,1909)
LAYERS=(1,2,3)
LABELS={0:"正常更新",1:"固定第一层注意力",2:"固定第二层注意力",3:"固定第三层注意力",4:"三层注意力都固定"}
def save(name,rows):
    with (OUT/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def evaluate():
    top=OUT.parents[1]
    frozen={rel:h for _,h,rel in (line.split() for line in (top/"FREEZE.md").read_text().splitlines())}
    plan=OUT/"PLAN.md"
    assert hashlib.sha256(plan.read_bytes()).hexdigest()==frozen[str(plan.relative_to(top))]
    rows=[]
    for seed in SEEDS:
        start=read(trunk(seed))
        base=start["probes"]["0"]
        ix=np.flatnonzero(np.array(list(base["per_fact_ok"]))=="1")
        for k in (0,256):
            ref=read(diagonal(seed,k))
            for layer in LABELS:
                if layer==0:r=ref
                elif layer==4:r=read(OUT.parent/"attention-ffn"/str(seed)/f"ffn-rest1-k{k}.json")
                else:
                    r=read(OUT/str(seed)/f"layer{layer}-k{k}.json")
                    assert r["steps_verified"]==128 and r["frozen_layer"]==layer
                    shifts=r["max_abs_shift"]
                    assert len(shifts)==24 and {n for n,v in shifts.items() if v==0}=={f"blocks.{layer-1}.attn.{proj}.weight" for proj in ("qkv","o")}
                for key in ("config","device","fed_sha256","phase2_hash","window","training_rows","training_span","route","omit","prefix_mode","midpoint_cut"):
                    assert r[key]==ref[key]
                p=r["probes"]
                assert p["0"]==base and set(p)==set(map(str,range(0,129,8)))
                x=arrays(p,ix).mean()
                counts=[sum(p[str(t)]["per_fact_ok"][i]=="1" for i in ix) for t in range(0,129,8)]
                np.testing.assert_allclose(x,100*(counts[0]+counts[-1]+2*sum(counts[1:-1]))/(32*len(ix)),rtol=0,atol=1e-10)
                rows.append(dict(seed=seed,layer=layer,k=k,retention=x,web=r["val_loss"]))
    assert len(rows)==80
    save("branches.csv",rows)
    def values(layer,k,col="retention"):
        return np.array([r[col] for r in rows if r["layer"]==layer and r["k"]==k])
    gain={g:values(g,256)-values(g,0) for g in LABELS}
    drop={g:gain[0]-gain[g] for g in LABELS}
    matrix=np.array([drop[g] for g in LAYERS])
    wins={g:sum(np.all(matrix[g-1]>np.delete(matrix,g-1,axis=0),axis=0)) for g in LAYERS}
    save("paired.csv",[dict(seed=seed,**{f"gain_{g}":gain[g][i] for g in LABELS},**{f"drop_{g}":drop[g][i] for g in LAYERS}) for i,seed in enumerate(SEEDS)])
    lines=["# 三层注意力分别固定的结果","","宽度 320，八个模型起点。比较正常连续读网页与从中点隔断。按每个模型起初能答对的旧题折算每百题成绩，先在 128 次更新期间按时间平均，再按模型等权平均。冻结只阻止该层的注意力权重更新，该层仍执行注意力计算。其他权重照常学习。","",
           "|设置|中点隔断|连续|回看收益 [95% 区间]|相对正常减少的收益 [95% 区间]|网页验证损失（隔断 / 连续）|",
           "|---|---:|---:|---:|---:|---:|"]
    for g,name in LABELS.items():
        lines.append(f"|{name}|{values(g,0).mean():.2f}|{values(g,256).mean():.2f}|{fmt(gain[g])}|{fmt(drop[g]) if g else '基准'}|{values(g,0,'web').mean():.4f} / {values(g,256,'web').mean():.4f}|")
    lines+=["","各层单独冻结后造成的收益下降，在 8 个种子中排名第一的次数："+
            "，".join(f"第{g}层 {wins[g]}/8" for g in LAYERS)+"。","","|两层造成的收益下降之差|均值 [同时 95% 区间]|前者更大的种子数|","|---|---:|---:|"]
    best=max(LAYERS,key=lambda g:drop[g].mean())
    level=1-.05/3
    for a,b in combinations(LAYERS,2):
        contrast=drop[a]-drop[b]
        lines.append(f"|第 {a} 层减第 {b} 层|{fmt(contrast,level)}|{sum(contrast>0)}/8|")
    confirmed=wins[best]>4 and all(interval(drop[best]-drop[g],level)[1]>0 for g in LAYERS if g!=best)
    lines+=["",f"平均下降最大的是第 {best} 层。按事先登记的多数种子与两两同时区间标准，{'支持' if confirmed else '未能确认'}该层强于另两层。单条件区间为配对 t 区间；三项层间差值按 Bonferroni 同时校正。","",
            "新增 48 个单层训练分支，复用 16 个正常分支和 16 个全注意力冻结分支。逐分支核对起点、网页输入与目标哈希、17 次测验和独立计算的保留率。每个新增分支均在 128 步中屏蔽该层两个注意力矩阵的更新；最终只有指定两张量位移为零，其余 22 个张量均有位移。各层冻结也可能改变持续学习和遗忘的总体幅度，各层的下降量不能当作彼此独立、可相加的贡献。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":evaluate()
