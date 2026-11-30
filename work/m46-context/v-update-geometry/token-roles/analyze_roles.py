from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import t

DIR=Path(__file__).resolve().parent
HOLD=DIR/"holdout"
STUDIES={"主分析":(DIR,range(5102,5113)),"固定架构复验":(HOLD,range(6201,6209))}
WIDTHS=(320,384)
LABELS={"all":"全部位置","name":"人物名字","relation":"关系短语","answer_prefix":"已给出的答案前缀","separator":"开始的换行符",
        "name_count":"名字（等词元数）","relation_count":"短语（等词元数）","name_energy":"名字（等扰动能量）","relation_energy":"短语（等扰动能量）"}
PARTS=("name","relation","answer_prefix","separator")

def load(p):return json.loads(p.read_text())
def table(file,rows):
    with (DIR/file).open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def ci(x,cov=.95,n=5):
    x=np.asarray(x)
    m=x.mean()
    half=t.ppf((1+cov)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return f"{m:+.{n}f} [{m-half:+.{n}f}, {m+half:+.{n}f}]"
def accuracy(ok):return 100*ok.count("1")/len(ok)
def reduced(rows,k,**select):
    return np.array([r[k] for r in rows if all(r[f]==v for f,v in select.items())])
def arc(delta):
    assert len(delta)==16
    return (sum(delta[:-1])+.5*delta[-1])/16

def main():
    local=[];checks=[];exact=[];ties=[]
    for label,(path,seeds) in STUDIES.items():
        for seed in seeds:
            for w in WIDTHS:
                trace=load(path/f"{seed}-{w}-roles.json")
                for r in trace:
                    p=r["probe"];e=p["effects"]
                    checks.append(dict(seed=seed,width=w,step=r["step"],replay=p["replay_error"],
                        add_error=e["all"]["whole"]-sum(e[k]["whole"] for k in PARTS)))
                for role in LABELS:
                    means={metric:np.mean([r["probe"]["effects"][role][metric] for r in trace]) for metric in ("whole","first","last")}
                    local.append(dict(study=label,seed=seed,width=w,role=role,**means,
                        step16=trace[0]["probe"]["effects"][role]["whole"],
                        tokens=trace[0]["probe"]["token_counts"].get(role,None)))
                if path!=HOLD:continue
                control=load(path/f"{seed}-{w}-control.json")
                treated=load(path/f"{seed}-{w}-momentum.json")
                other=load(path/f"{seed}-{704-w}-control.json")
                start=control["probes"]["0"]["per_fact_ok"]
                ids=[i for i,(a,b) in enumerate(zip(start,other["probes"]["0"]["per_fact_ok"])) if a==b=="1"]
                probes=load(path/f"{seed}-{w}-exact.json")
                def selected(raw,step):
                    flags=raw["probes"][str(step)]["per_fact_ok"]
                    return "".join(flags[i] for i in ids)
                local_diff=[];bit_err=[];direct_err=[]
                for q in probes:
                    native=selected(treated,q["step"])
                    assert len(native)==len(q["native"]["ok"])
                    local_diff.append(sum(a!=b for a,b in zip(native,q["native"]["ok"])))
                    bit_err.append(q["check_bits"]);direct_err.append(q["check_flips"])
                ties.append(dict(seed=seed,width=w,native_diffs=sum(local_diff),revert_flips=sum(direct_err),bits_max=max(bit_err)))
                for role in ["all",*PARTS]:
                    loss=[accuracy(q["native"]["ok"])-accuracy(q[role]["ok"]) for q in probes]
                    bit=[q["native"]["bits"]-q[role]["bits"] for q in probes]
                    first=[q["native"]["first"]-q[role]["first"] for q in probes]
                    gain=[accuracy(selected(treated,q["step"]))-accuracy(selected(control,q["step"])) for q in probes]
                    exact.append(dict(seed=seed,width=w,role=role,loss=arc(loss),bits=arc(bit),first=arc(first),total_gain=arc(gain)))
    table("local-by-seed.csv",local);table("exact-by-seed.csv",exact);table("checks.csv",checks)
    lines=["# 答旧题时，第一层 V 从哪些位置影响答案","","完整人名位置对旧答案的总体影响大于关系短语，窄模型尤其明显。主分析中人名平均 9.24 个词元，关系短语 4.37 个；抽取相同数量的词元时，两组实验的平均局部优势均接近零。独立复验里，仅在人名处换回隔断 V，窄模型每百题平均少答对 2.30 道，仅在关系短语处换回则少答对 1.06 道。","",
        "主试验复用 12 对模型（首对为技术复核，主分析 11 对），另在 8 对已有独立模型和人物题上复验。每个模型读相同的 128 步网页。所有操作保留提示原文，只在答旧题的不同位置上干预第一层 V 的信号。一共运行 24 条主试验和 32 条复验轨迹。复验两宽度同为 8 个注意力头、前馈宽度 640，均无额外复习；网页顺序复用。","",
        "题目形如“某人 was born in …”。人名与关系短语按实际分词核查，开头换行和作答时给出的正确答案前缀另外计分。人物名字可能包含多个词元。",""]
    for label,(path,seeds) in STUDIES.items():
        lines+=[f"## {label}的局部干预","",
          "每 16 步正反微调 V，幅度为其权重长度的 0.1%。测得正确答案 log₂ 概率的中心差分（bit），数值越大表示沿观察到的方向走，正确答案获得的支持越多。先对八个时刻取平均，再按种子汇总。","",
          "|允许变化的位置|完整答案，窄 / 宽|仅首个答案词，窄 / 宽|仅最后一个答案词，窄 / 宽|第 16 步完整答案，窄 / 宽|","|---|---:|---:|---:|---:|"]
        def v(w,role,key="whole"):return reduced(local,key,study=label,width=w,role=role)
        for role,name in LABELS.items():
            values=[" / ".join(f"{v(w,role,key).mean():.5f}" for w in WIDTHS) for key in ("whole","first","last","step16")]
            lines.append("|"+name+"|"+"|".join(values)+"|")
        lines+=["", "名字与短语的两个预登记主比较，各用 97.5% 配对 t 区间。"]
        for suffix in ("","_count","_energy"):
            a,b=[v(w,"name"+suffix)-v(w,"relation"+suffix) for w in WIDTHS]
            coverage=.95 if suffix else .975
            title={"":"原始","_count":"相同词元数（每题固定四套抽样）","_energy":"每题相同总扰动能量"}[suffix]
            lines.append(f"\n{title}：名字减关系短语（两宽度平均）{ci((a+b)/2,coverage)} bit；该贡献差在窄模型减宽模型为 {ci(a-b,coverage)} bit。")
        lines.append("\n按题权统计每题的有效输入词元数："+ "，".join(f"{LABELS[k]} {v(320,k,'tokens').mean():.2f}" for k in PARTS)+"。")
    lines+=["","## 换回真实训练过的 V，旧题实际少答对多少","",
        "在 8 对固定架构的模型上，从同一知识检查点分开训练。一个模型积累连读带来的 V 动量，另一个全程隔断。在同一训练步临时把前者的 V 换成后者的 V，限制换回的位置，保留前者其余全部参数。整道题的所有答案词都须排第一才计为答对。下表为每百道题全程平均减少的题数（95% 配对种子区间）；各位置单独回退，允许相互作用。","",
        "|换回 V 的位置|宽 320|宽 384|完整正确答案 log₂ 概率下降，窄 / 宽|","|---|---:|---:|---:|"]
    def ev(w,role,key="loss"):return reduced(exact,key,width=w,role=role)
    for role in ["all",*PARTS]:
        a,b=[ev(w,role) for w in WIDTHS]
        u,vv=[ev(w,role,"bits") for w in WIDTHS]
        lines.append(f"|{LABELS[role]}|{ci(a,n=2)}|{ci(b,n=2)}|{u.mean():.4f} / {vv.mean():.4f}|")
    primary=np.mean([ev(w,"name")-ev(w,"relation") for w in WIDTHS],axis=0)
    lines+=["",f"预登记的实际答题对比：仅在人名处换回 V 比仅在关系短语处换回 V，多损失 {ci(primary,n=2)} 道（两宽度平均，8 个种子配对）。",
        "",f"这批实验中整个原生动量分支相对全隔断的全程收益为 {ev(320,'all','total_gain').mean():.2f} / {ev(384,'all','total_gain').mean():.2f} 道。整段训练后的 V 差，与单次 0.1% 微调是不同干预；整段收益比较两个完整模型，回退则只替换其中一个模型的 V；两者允许有抵消或相互作用，不宜据此计算 V 解释了多少百分比。",
        "",f"核查：主分析与复验的局部干预覆盖 {len(checks)} 个模型时刻。全位置注入与直接改权重最大差 {max(r['replay'] for r in checks):.8f} bit，四角色贡献相加与全位置干预最大差 {max(abs(r['add_error']) for r in checks):.8f} bit。真实权重回退中，整矩阵回退与全位置注入共 {sum(r['revert_flips'] for r in ties)} 个逐题判断有差异，平均 log₂ 概率最大差 {max(r['bits_max'] for r in ties):.7f} bit；临时评分与同轮原训练器的对应计分共 {sum(r['native_diffs'] for r in ties)} 个逐题差异。",
        "", "角色与位置在该题型中固定相关。本实验定位旧题作答时变化从哪里传入，无法定位新文章中哪些词造成遗忘，也无法证明旧知识储存在名字里。两组共用一个语料来源。",
        "", "[主方案](PLAN.md) · [复验及实际成绩方案](REPLICATION-PLAN.md) · [局部数据](local-by-seed.csv) · [答题数据](exact-by-seed.csv)"]
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
