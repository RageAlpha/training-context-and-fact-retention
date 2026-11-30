import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
STUDY=OUT.parent
sys.path.insert(0,str(STUDY/"parameter-groups"))
from analyze_groups import arrays,diagonal,fmt,interval,read,trunk
SETS=("0","2","3","23","1","12","13","123")

def load_arm(s,f,k):
    if f=="0":return read(diagonal(s,k))
    if f=="123":return read(STUDY/"attention-ffn"/str(s)/f"ffn-rest1-k{k}.json")
    root=STUDY/"attention-layers" if len(f)==1 else OUT
    return read(root/str(s)/f"layer{f}-k{k}.json")

def score(r,ref,base,ix):
    assert r["probes"]["0"]==base
    for key in ("config","fed_sha256","phase2_hash","window","device","training_span","training_rows","route","omit"):
        assert r[key]==ref[key]
    probes=r["probes"]
    assert set(probes)==set(map(str,range(0,129,8)))
    val=arrays(probes,ix).mean()
    n=[sum(probes[str(i)]["per_fact_ok"][j]=="1" for j in ix) for i in range(0,129,8)]
    np.testing.assert_allclose(val,100*(n[0]+n[-1]+2*sum(n[1:-1]))/(32*len(ix)),rtol=0,atol=1e-10)
    return val

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    top=STUDY.parent;plan=OUT/"PLAN.md"
    freezes={rel:h for _,h,rel in (line.split() for line in (top/"FREEZE.md").read_text().splitlines())}
    assert hashlib.sha256(plan.read_bytes()).hexdigest()==freezes[str(plan.relative_to(top))]
    rows=[]
    for seed in range(1901,1909):
        start=read(trunk(seed))["probes"]["0"]
        ix=np.flatnonzero(np.array(list(start["per_fact_ok"]))=="1")
        for k in (0,256):
            ref=read(diagonal(seed,k))
            for f in SETS:
                r=load_arm(seed,f,k)
                assert r["midpoint_cut"]==(k==0) and r["prefix_mode"]==ref["prefix_mode"]
                if f in ("23","12","13"):
                    assert r["frozen_layer"]==list(map(int,f)) and r["steps_verified"]==128
                    zero={n for n,v in r["max_abs_shift"].items() if v==0}
                    assert zero=={f"blocks.{int(i)-1}.attn.{j}.weight" for i in f for j in ("qkv","o")}
                    assert len(r["max_abs_shift"])==24
                rows.append(dict(seed=seed,frozen=f,read="123" if k else "0",
                                 retention=score(r,ref,start,ix),web=r["val_loss"]))
        for opened in ("1","23"):
            r=read(OUT/str(seed)/f"read{opened}.json")
            assert r["direct_reads"]==list(map(int,opened))
            assert all(r["cross_edges"][str(i)]==(8128 if str(i) in opened else 0) for i in (1,2,3))
            assert list(r["audited_calls"].values())==[128]*3
            assert len(r["max_abs_shift"])==24 and min(r["max_abs_shift"].values())>0
            rows.append(dict(seed=seed,frozen="0",read=opened,retention=score(r,ref,start,ix),web=r["val_loss"]))
    assert len(rows)==144
    save("branches.csv",rows)
    def v(f,r,key="retention"):
        return np.array([x[key] for x in rows if x["frozen"]==f and x["read"]==r])
    g={f:v(f,"123")-v(f,"0") for f in SETS}
    eff=g["0"]-g["23"]
    joint=g["2"]+g["3"]-g["0"]-g["23"]
    eff_off=g["1"]-g["123"]
    joint_off=g["12"]+g["13"]-g["1"]-g["123"]
    first=v("0","1")-v("0","0")
    upper=v("0","23")-v("0","0")
    contrasts={"两高层同时固定的损失":eff,"高层同时固定超出各自损失之和":joint,
               "只固定第一层的损失减同时固定高两层的损失":g["23"]-g["1"],
               "第一层已固定时再固定两高层的损失":eff_off,"第一层已固定时的超加损失":joint_off,
               "只准第一层直接跨界减只准高层直接跨界":first-upper,
               "只准第一层直接跨界减正常连续":first-g["0"],"只准两高层直接跨界减正常连续":upper-g["0"]}
    lines=["# 高层注意力的更新与读取","",
           "同一批 8 个宽度 320 的人物题模型。下表均按每百道起点已会题在后续网页训练期间平均答对几道折算。","",
           "## 实验一：禁止不同注意力权重更新，连续读法下各层仍可读取前文","",
           "|固定的层|隔断成绩|连续成绩|连续减隔断 [95% 区间]|网页损失（隔断 / 连续）|","|---|---:|---:|---:|---:|"]
    for f in SETS:
        lab="无" if f=="0" else "、".join(f)
        lines.append(f"|{lab}|{v(f,'0').mean():.2f}|{v(f,'123').mean():.2f}|{fmt(g[f])}|{v(f,'0','web').mean():.4f} / {v(f,'123','web').mean():.4f}|")
    lines+=["","## 实验二：允许指定层直接跨中点读取，所有参数都更新","","|能直接跨界的层|旧题成绩|相对全隔断的收益|网页损失|","|---|---:|---:|---:|"]
    for r,label in (("0","无"),("1","第一层"),("23","第二、三层"),("123","全部")):
        lines.append(f"|{label}|{v('0',r).mean():.2f}|{(v('0',r)-v('0','0')).mean():+.2f}|{v('0',r,'web').mean():.4f}|")
    lines+=["","## 事先指定的配对比较","","|比较|均值 [95% 区间]|均值 [90% 区间]|为正种子数|","|---|---:|---:|---:|"]
    for name,x in contrasts.items():
        lines.append(f"|{name}|{fmt(x)}|{fmt(x,.90)}|{sum(x>0)}/8|")
    save("paired.csv",[dict(seed=s,**{f"gain_freeze_{f}":g[f][i] for f in SETS},
                            gain_read_first=first[i],gain_read_upper=upper[i],
                            **{n:x[i] for n,x in contrasts.items()}) for i,s in enumerate(range(1901,1909))])
    lines+=["","损失为正常连续减隔断收益的下降，超加损失为两高层一起固定的损失减各自单独固定损失之和。区间用 8 个种子的配对 t 区间，各比较未作全局多重校正。判为效果在 ±1 道内需整个 90% 区间均满足。","",
            "48 个双层冻结分支、16 个选择读取层分支为本轮新增。80 个对照分支来自同一批实验。核对每个分支的初始已会题、实际训练词元与目标、17 个测试点及独立的保留率计数。选择读取层时每层的 128 个训练前向均审计；开放层每个 512 位置注意力掩码有 8128 个跨中点位置对，其余层为零。测验时使用相同的评测条件。高层可以处理第一层传来的信息；未直接干预这种间接传递。本研究没有测量其它模型规模、单个注意力头或前馈网络的补偿。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
