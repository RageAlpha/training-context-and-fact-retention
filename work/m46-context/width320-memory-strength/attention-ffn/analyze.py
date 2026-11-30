import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"parameter-groups"))
from analyze_groups import fmt, interval, arrays, read, diagonal, trunk

SEEDS=range(1901,1909)
LABELS={"a":"只更新注意力","f":"只更新前馈网络","af":"注意力和前馈都更新",
        "r":"只更新其余参数","ar":"注意力和其余参数更新","fr":"前馈和其余参数更新","afr":"全部参数更新"}
def load_arm(s,k,c):
    if c=="afr":return read(diagonal(s,k))
    if c in ("af","r"):
        return read(OUT.parent/"parameter-groups"/str(s)/f"g{1 if c=='af' else 2}-k{k}.json")
    active="attention" if "a" in c else "ffn"
    return read(OUT/str(s)/f"{active}-rest{int('r' in c)}-k{k}.json")

def write_csv(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate():
    top=OUT.parents[1]
    freezes={rel:h for _,h,rel in (line.split() for line in (top/"FREEZE.md").read_text().splitlines())}
    assert hashlib.sha256((OUT/"PLAN.md").read_bytes()).hexdigest()==freezes[str((OUT/"PLAN.md").relative_to(top))]
    rows=[]
    for s in SEEDS:
        seed=read(trunk(s))
        base=seed["probes"]["0"]
        ids=np.flatnonzero(np.array(list(base["per_fact_ok"]))=="1")
        for k in (0,256):
            control=read(diagonal(s,k))
            for c in LABELS:
                r=load_arm(s,k,c)
                assert r["probes"]["0"]==base
                assert set(r["probes"])==set(map(str,range(0,129,8)))
                for key in ("prefix_mode","route","midpoint_cut","omit","fed_sha256","phase2_hash","window","device","training_span","training_rows"):
                    assert r[key]==control[key]
                if c in ("a","f","ar","fr"):
                    groups=r["max_abs_shift"]
                    for n,v in groups.items():
                        code="a" if ".attn." in n else "f" if ".ffn." in n else "r"
                        assert (v>0)==(code in c)
                    assert len(groups)==24
                    assert r["config"]==dict(seed["config"],gfreeze=int("r" not in c))
                mean=arrays(r["probes"],ids).mean()
                counts=[sum(r["probes"][str(i)]["per_fact_ok"][j]=="1" for j in ids) for i in range(0,129,8)]
                alt=100*(counts[0]+counts[-1]+2*sum(counts[1:-1]))/(32*len(ids))
                np.testing.assert_allclose(mean,alt,rtol=0,atol=1e-10)
                rows.append(dict(seed=s,condition=c,k=k,retention=mean,web=r["val_loss"]))
    assert len(rows)==112
    write_csv("branches.csv",rows)
    def values(c,k,col="retention"):
        return np.array([r[col] for r in rows if r["condition"]==c and r["k"]==k])
    g={c:values(c,256)-values(c,0) for c in LABELS}
    lines=["# 注意力与前馈网络的更新对照","","沿用同一批宽度 320 模型。每种设置用相同文章比较中间隔断与连续两种读法。数字表示继续读文章时，每百道起点已会的旧题平均仍能答对几道。其余参数包括词嵌入、输出层与归一化。","",
           "|更新条件|隔断|连续|回看收益 [95% 配对区间]|网页验证损失（隔断 / 连续）|","|---|---:|---:|---:|---:|"]
    for c,label in LABELS.items():
        lines.append(f"|{label}|{values(c,0).mean():.2f}|{values(c,256).mean():.2f}|{fmt(g[c])}|{values(c,0,'web').mean():.4f} / {values(c,256,'web').mean():.4f}|")
    contrasts={"主要比较：只更新注意力减只更新前馈":g["a"]-g["f"],
               "其余参数更新时：注意力减前馈":g["ar"]-g["fr"],
               "从全部更新到冻结注意力，减少的收益":g["afr"]-g["fr"],
               "从全部更新到冻结前馈，减少的收益":g["afr"]-g["ar"],
               "两组矩阵的交互（其余参数固定）":g["af"]-g["a"]-g["f"],
               "两组矩阵的交互（其余参数更新）":g["afr"]-g["ar"]-g["fr"]+g["r"]}
    lines+=["","|配对差值|均值 [95% 区间]|正 / 负 / 零种子数|","|---|---:|---:|"]
    for label,v in contrasts.items():
        lines.append(f"|{label}|{fmt(v)}|{sum(v>0)} / {sum(v<0)} / {sum(v==0)}|")
    lines+=["","|等效性对照（界限 ±1 道）|自身收益 [90% 区间]|与正常收益的差 [90% 区间]|","|---|---:|---:|"]
    for c in ("a","f","ar","fr"):
        lines.append(f"|{LABELS[c]}|{fmt(g[c],.90)}|{fmt(g[c]-g['afr'],.90)}|")
    write_csv("paired.csv",[dict(seed=s,**{c:v[i] for c,v in g.items()}) for i,s in enumerate(SEEDS)])
    lines+=["","共 64 个新增分支，复用 48 个历史分支。所有新分支逐一核对文章内容与顺序、检查点、17 次测量、冻结参数的零位移及获准更新的每个权重张量的非零位移。统计单位为 8 个种子；各区间未作多重比较校正。各条件改变了学习网页和遗忘旧题的整体幅度，比较的是在对应条件下增加回看的效果。单独更新所得收益不能直接当作正常训练的贡献份额。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":evaluate()
