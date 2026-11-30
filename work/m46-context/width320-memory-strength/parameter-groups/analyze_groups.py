import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from history import arrays
from paths import NEW,read,diagonal,trunk

def interval(x,level=.95):
    m=np.mean(x); h=t.ppf((1+level)/2,7)*np.std(x,ddof=1)/np.sqrt(8)
    return m,m-h,m+h
def fmt(x,level=.95):
    m,lo,hi=interval(x,level);return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
def main():
    rows=[]
    for s in range(1901,1909):
        start=read(trunk(s))["probes"]["0"]
        ix=np.flatnonzero(np.array(list(start["per_fact_ok"]))=="1")
        for k in (0,256):
            base=read(diagonal(s,k))
            for g in (0,1,2):
                r=base if not g else read(OUT/str(s)/f"g{g}-k{k}.json")
                assert r["probes"]["0"]==start
                assert (r["phase2_hash"],r["fed_sha256"])==(base["phase2_hash"],base["fed_sha256"])
                for key in ("prefix_mode","midpoint_cut","window","training_span","training_rows","route","omit","device"):
                    assert r[key]==base[key]
                if g:
                    steps=r["max_abs_shift_by_parameter"]
                    assert max(steps["matrix" if g==2 else "other"].values())==0
                    assert max(steps["matrix" if g==1 else "other"].values())>0
                assert r["config"]==dict(base["config"],gfreeze=g)
                assert set(r["probes"])==set(map(str,range(0,129,8)))
                rows.append(dict(seed=s,condition=g,k=k,retention=arrays(r["probes"],ix).mean(),web_loss=r["val_loss"]))
    with (OUT/"branches.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def values(g,k,key="retention"):
        return np.array([r[key] for r in rows if r["condition"]==g and r["k"]==k])
    gains=[values(g,256)-values(g,0) for g in range(3)]
    lines=["# 参数冻结对照","","在没有额外复习的同一批 8 个原始起点上，改变读网页时哪些参数能更新。每种条件用相同配置和相同文章分别比较连续和隔断。旧题成绩以每百题计，网页损失为训练结束时验证集损失，越低越好。","",
           "|允许更新的参数|隔断成绩|连续成绩|回看收益 [95% 配对区间]|网页损失（隔断 / 连续）|","|---|---:|---:|---:|---:|"]
    for g,label in enumerate(("全部","只更新隐藏矩阵","只更新其余参数")):
        lines.append(f"|{label}|{values(g,0).mean():.2f}|{values(g,256).mean():.2f}|{fmt(gains[g])}|{values(g,0,'web_loss').mean():.4f} / {values(g,256,'web_loss').mean():.4f}|")
    lines+=["",f"主要比较：只更新隐藏矩阵减只更新其余参数的回看收益差 {fmt(gains[1]-gains[2])}。","",
            "|对照|收益减正常值 [95% 区间]|收益减正常值 [90% 区间]|自身收益 [90% 区间]|","|---|---:|---:|---:|"]
    for g,label in ((1,"只更新隐藏矩阵"),(2,"只更新其余参数")):
        lines.append(f"|{label}|{fmt(gains[g]-gains[0])}|{fmt(gains[g]-gains[0],.90)}|{fmt(gains[g],.90)}|")
    lines+=["","区间以 8 个种子为重复单位，未作多重比较校正。近零与接近正常的预设容差均为 1 道。冻结参数组的起终点最大绝对位移均为零，允许更新组有非零位移；每条分支保存了逐参数核查结果。隐藏矩阵和其余参数分别使用原设置中的 Muon 与 Adam 类更新规则，冻结改变了继续训练的过程与整体遗忘程度。此处可判断允许哪组参数更新会改变该效应，不能进一步识别单个参数、优化器或所有起点差异的成因。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
