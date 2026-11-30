from pathlib import Path
import csv
import json
import runpy
import numpy as np

DIR=Path(__file__).resolve().parent
previous=runpy.run_path(str(DIR.parent/"analyze.py"))
read,score,ci=(previous[k] for k in ("read","score","ci"))
WIDTHS,SEEDS=previous["WIDTHS"],previous["SEEDS"]
ARMS={"first4":"只用第 1–4 次","next4":"只用第 5–8 次","equal_next4":"第 5–8 次，写入动量的幅度与前四匹配","front8":"第 1–8 次一起用"}
def write_csv(name,rows):
    with (DIR/name).open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def main():
    replay=read(DIR/"replay.json")
    previous_audit=read(DIR.parent/"replay.json")
    old=DIR.parent if previous_audit["replay_all"] else previous["OLD"]
    rows=[];norms=[]
    split_err=[];full_err=[];match_err=[];factors=[]
    for s in SEEDS:
        refs={w:read(old/f"{s}-{w}-none.json") for w in WIDTHS}
        ids=np.flatnonzero(np.logical_and.reduce([np.array(list(r["probes"]["0"]["per_fact_ok"]))=="1" for r in refs.values()]))
        assert refs[320]["fed_sha256"]==refs[384]["fed_sha256"]
        for w in WIDTHS:
            base=score(refs[w],ids)
            traces={}
            for a in ARMS:
                folder=DIR.parent if a=="front8" and not replay["rerun"] else DIR
                raw=read(folder/f"{s}-{w}-{a}.json")
                assert all(raw[k]==refs[w][k] for k in ("config","fed_sha256","phase2_hash"))
                assert raw["probes"]["0"]==refs[w]["probes"]["0"]
                scores=score(raw,ids)
                diff=scores-base
                rows.append(dict(seed=s,width=w,arm=a,n=len(ids),base=base[0],score=scores[0],gain=diff[0],end_gain=diff[1],bits_saved=-diff[2],web_delta=diff[3]))
                if a!="front8":
                    rec=read(folder/f"{s}-{w}-{a}-trace.json")
                    assert len(rec)==128
                    traces[a]=rec
                    split_err+= [r["split_err"] for r in rec]
                    full_err+= [r["full_err"] for r in rec]
            a=traces["first4"];b=traces["next4"];c=traces["equal_next4"]
            err=max(abs(u["applied"]/v["applied"]-1) for u,v in zip(c,a))
            match_err.append(err);assert err <1e-4
            scales=[r["scale"] for r in c];factors.extend(scales)
            norms.append(dict(seed=s,width=w,first_norm=np.mean([r["applied"] for r in a]),
                next_norm=np.mean([r["applied"] for r in b]),matched_norm=np.mean([r["applied"] for r in c]),
                median_scale=np.median(scales),min_scale=min(scales),max_scale=max(scales),max_match_err=err))
    write_csv("paired-results.csv",rows);write_csv("norms.csv",norms)
    def vals(w,a,k="gain"):
        return np.array([r[k] for r in rows if (r["width"],r["arm"])==(w,a)])
    def avg(a,k="gain"):return np.mean([vals(w,a,k) for w in WIDTHS],axis=0)
    first,next4,matched,eight=(avg(a) for a in ARMS)
    rawgap=first-next4
    equalgap=first-matched
    runs=len(list(DIR.glob("62??-???-*.json")))-len(list(DIR.glob("*-trace.json")))
    lines=["# 新文章切口后的前四次和随后四次预测","","把两个宽度合起来看，切口后第 1–4 次猜词带来的旧题收益比第 5–8 次更大。逐步匹配写入 V 动量的幅度后，前四仍有优势，主要体现在宽 320 模型。","",
        f"共 {runs} 条新增 128 步继续训练，在相同的八对三层模型上比较两个位置区间。每对的两个宽度（320、384）共享人物题和文章，均为 8 个注意力头，前馈宽度 640。每一步仍学习 8 段 × 512 次预测，只有指定预测对第一层 V 动量的贡献改用能跨界的信号。旧题正常测试。","",
        "每百道旧题多答对几道，均相对同一检查点的全隔断分支。全程为 17 次测验的梯形平均；表中单项配对区间为 95%。","","|处理|宽 320|宽 384|两宽度平均|","|---|---:|---:|---:|"]
    for arm,name in ARMS.items():
        lines.append(f"|{name}|{ci(vals(320,arm))}|{ci(vals(384,arm))}|{ci(avg(arm))}|")
    lines+=["","## 两项预登记比较","",
        f"前四减随后四：{ci(rawgap,.975)} 道，{(rawgap>0).sum()}/8 个种子为正。前四减等幅随后四：{ci(equalgap,.975)} 道，{(equalgap>0).sum()}/8 为正。每对种子先取两个宽度的均值，两项各给 97.5% t 区间。", "",
        f"按宽度分别看，前四减随后四为窄模型 {ci(vals(320,'first4')-vals(320,'next4'))} 道，宽模型 {ci(vals(384,'first4')-vals(384,'next4'))} 道（各自描述性 95% 区间）。","",
        f"等幅随后四减自然随后四（探索性）：{ci(matched-next4)} 道。前八一起用减只用前四（探索性）：{ci(eight-first)} 道。两种位置单独干预的轨迹会分开演化。",
        "","|处理|最后一次测验，窄 / 宽|全程正确答案损失减少，bit，窄 / 宽|网页验证损失差，窄 / 宽|","|---|---:|---:|---:|"]
    for arm,name in ARMS.items():
        pairs=[" / ".join(f"{vals(w,arm,k).mean():+.{n}f}" for w in WIDTHS) for k,n in (("end_gain",2),("bits_saved",4),("web_delta",5))]
        lines.append("|"+name+"|"+"|".join(pairs)+"|")
    lines+=["","## 幅度与重放核查","",
        f"等幅组给第 5–8 次保留各自的更新方向，把每一步新写入的 V 动量差的矩阵长度调整到另一个同种子、同宽度前四分支的实测值。共匹配 {len(factors)} 个训练步，最大相对误差 {max(match_err):.2e}。缩放倍数中位数 {np.median(factors):.2f}，范围 {min(factors):.2f}–{max(factors):.2f}。此控制匹配新写入信号的长度；优化器非线性、跨步累积和权重轨迹也影响成绩。", "",
        f"首对模型的前八联合干预重放，相比上轮的全程成绩差为 {replay['errors'][0]:+.3f}、{replay['errors'][1]:+.3f} 道。前八参照用{'本轮重新计算' if replay['rerun'] else '上一轮配对结果'}，全隔断参照复用上轮核查的轨迹。所有条件核对起始成绩和训练输入、目标哈希。第一步两个四位置的动量向量相加，其范数与上一轮前八干预的范数吻合（相对误差小于 0.001）。选定位置加其余位置的梯度重建最大相对误差 {max(split_err):.2e}，完整动量差重建的最大相对误差 {max(full_err):.2e}。", "",
        "数据范围为同一批小模型、合成人物事实和人工切口；本轮对照的是训练时 V 动量这条路径。", "",
        "[预登记](PLAN.md) · [逐种子成绩](paired-results.csv) · [幅度核查](norms.csv)"]
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
