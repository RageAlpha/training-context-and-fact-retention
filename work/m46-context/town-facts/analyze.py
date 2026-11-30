"""Validate matched streams; report retention averaged over training, paired by seed."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
PRIOR=OUT.parent/"residual-positions"
sys.path.insert(0,str(PRIOR))
from stats import score, stats, show, write_csv

TASKS=("people","town")
SEEDS=range(611,619)
ARMS=("split-none","allnear-1","allnear-4","allnear-8","allnear-128","continuous-none")
LABEL=("完全隔断","仅头1个","仅头4个","仅头8个","仅头128个","连续")
ATTR=("国家","河流","山","菜","建城年份")

def path(task,arm,s):
    if arm in ("allnear-1","allnear-4"):
        base=OUT/"early/runs"/task
    else:
        base=OUT/"runs" if task=="town" else PRIOR/"confirmation"
    return base/arm/f"{s}.json"

def summarize_subset(raw,ix):
    flags=raw["probes"]
    series=[sum(flags[str(j)]["per_fact_ok"][i]=="1" for i in ix)*100/len(ix) for j in range(0,129,8)]
    return mean((a+b)/2 for a,b in zip(series,series[1:]))

def minus(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]

def main():
    corpus=np.memmap(OUT/"read/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
    metrics=defaultdict(list)
    subsets=defaultdict(list)
    rows=[]; checks=[]; matched=[]
    for s in SEEDS:
        batch_schedule=np.load(PRIOR/f"starts/{s}.npy")
        digests=[hashlib.sha256(),hashlib.sha256()]
        for starts in batch_schedule:
            xy=corpus[starts[:,None]+np.arange(513)].astype(np.int64)
            assert xy.shape==(8,513) and not (xy==0).any()
            digests[0].update(xy.tobytes())
            digests[1].update(xy[:,:-1].tobytes());digests[1].update(xy[:,1:].tobytes())
        trunks={task:json.loads(((OUT if task=="town" else PRIOR)/f"trunks/{s}.json").read_text()) for task in TASKS}
        towncfg=trunks["town"]["config"]
        assert towncfg==dict(trunks["people"]["config"],gckpt=towncfg["gckpt"])
        assert towncfg["seed"]==towncfg["fseed"]==s
        assert len({hashlib.sha256(Path(trunk["config"]["gckpt"]).read_bytes()).hexdigest() for trunk in trunks.values()})==2
        ids={t:{i for i,v in enumerate(trunks[t]["probes"]["0"]["per_fact_ok"]) if v=="1"} for t in TASKS}
        both=sorted(ids["people"] & ids["town"])
        assert both
        checks.append(dict(seed=s,people_initial=len(ids["people"]),town_initial=len(ids["town"]),common_positions=len(both),phase2_sha256=digests[0].hexdigest(),inputs_targets_sha256=digests[1].hexdigest()))
        for t in TASKS:
            for arm in ARMS:
                raw=json.loads(path(t,arm,s).read_text())
                assert raw["config"]==trunks[t]["config"] and raw["probes"]["0"]==trunks[t]["probes"]["0"]
                assert (raw["phase2_hash"],raw["fed_sha256"])==tuple(h.hexdigest() for h in digests)
                assert raw["window"]==128 and raw["params"]==1500480 and raw["training_span"]==512 and raw["omit"]=="none"
                if arm.startswith("allnear"):
                    assert raw["route"]=="near" and raw["boundary_k"]==int(arm.split("-")[1])
                else:assert raw["prefix_mode"]==arm.split("-")[0] and raw["route"]=="plain"
                auc,end,bits,web,initial=score(raw)
                assert initial==len(ids[t]) and abs(auc-summarize_subset(raw,sorted(ids[t])))<1e-8
                metrics[t,arm].append(auc)
                rows.append(dict(task=t,arm=arm,seed=s,initial=initial,auc=auc,end=end,bits=bits,web=web))
                matched.append(dict(task=t,arm=arm,seed=s,n=len(both),auc=summarize_subset(raw,both)))
                if t=="town":
                    for n,name in enumerate(ATTR):
                        ix=sorted(i for i in ids[t] if i%5==n)
                        if ix:subsets[name,arm].append(summarize_subset(raw,ix))
    write_csv(OUT/"arm-results.csv",rows);write_csv(OUT/"controls.csv",checks);write_csv(OUT/"matched.csv",matched)
    lines=["M46 / S09　用城镇资料复验前文隔断效应，并定位前8个预测位置","",
           "8个种子 611–618，1500480 参数 GPT，后续每层窗口128、学习率0.001、128步。每组每步的4096个目标均计入训练，考题条件相同；同种子内后续训练输入和目标逐批核验一致。模型先背64个实体各5条人工事实，只在该模型原先会答的题上测保留率。每8步一次，共17次，报告梯形时间平均。",""]
    for t,label in zip(TASKS,("人物","城镇")):
        learned=[r["initial"] for r in rows if r["task"]==t and r["arm"]==ARMS[0]]
        lines.append(f"{label}，每个种子起初会答 {min(learned)}–{max(learned)} 道（共320道）。条件 / 全程% / 终点% / 全程正确答案比特增量 / 网页验证损失")
        for a,n in zip(ARMS,LABEL):
            rr=[v for v in rows if v["task"]==t and v["arm"]==a]
            lines.append(n+"　"+"　".join(f"{mean(v[m] for v in rr):.3f}" for m in ("auc","end","bits","web")))
        floor=metrics[t,ARMS[0]]; full=metrics[t,ARMS[-1]]
        e1,e4,e8=(minus(metrics[t,a],floor) for a in ARMS[1:4])
        total=minus(full,floor);residual=minus(full,metrics[t,"allnear-128"])
        eight_majority=[x-y/2 for x,y in zip(e8,total)]
        four_majority=[x-y/2 for x,y in zip(e4,e8)]
        for n,v in (("连续减隔断",total),("前8相对隔断",e8),("前8增益减总增益一半",eight_majority),("第1个位置的增益",e1),("第2–4个的顺序增益",minus(e4,e1)),("第5–8个的顺序增益",minus(e8,e4)),("前4增益减前8增益的一半",four_majority)):
            lines.append(f"{n}　{show(v)}，{sum(x>0 for x in v)}/8 种子为正")
        lines.append("连续减前128，90%区间　"+show(residual,.90))
        lo,hi=stats(residual,.90)[1:]
        lines.append(f"连续和头8的两项95%区间下限均大于0且头8占多数：{min(stats(v)[1] for v in (total,e8,eight_majority))>0}；前128在±1实用界限内：{-1<lo and hi<1}。")
        lines.append("")
    for a,n in (("continuous-none","连续效应"),("allnear-8","前8效应")):
        diffs={t:minus(metrics[t,a],metrics[t,ARMS[0]]) for t in TASKS}
        lines.append(f"{n}，城镇减人物（各自原本会的题）　"+show(minus(diffs["town"],diffs["people"])))
        means={(t,arm):[v["auc"] for v in matched if v["task"]==t and v["arm"]==arm] for t in TASKS for arm in (ARMS[0],a)}
        m={t:minus(means[t,a],means[t,ARMS[0]]) for t in TASKS}
        lines.append(f"{n}，只用两任务起点都答对的实体×属性索引（人物与城镇两种问法），城镇减人物　"+show(minus(m["town"],m["people"])))
    lines+=["","城镇题型，描述性。连续减隔断与头8减隔断的全程差（百分点，双侧95%区间）。"]
    for name in ATTR:
        total=minus(subsets[name,ARMS[-1]],subsets[name,ARMS[0]])
        early=minus(subsets[name,"allnear-8"],subsets[name,ARMS[0]])
        lines.append(f"{name}（{len(total)}个种子）　{show(total)}　{show(early)}")
    lines+=["","原始论文式假设见 protocol.txt 和 early/protocol.txt。按种子配对计算 t 区间，各比较单独计算。各位置顺序增益依赖当前恢复顺序。全程平均的实用等效不等于每次测验相同。两类题都以固定句式背虚构资料。题型更换也改变语言模板和部分答案的长度，两任务效果大小的差异不能唯一归因为内容。各任务只对自己起初会的题计分。分组统计不代表真实地理知识、推理或更大模型。"]
    (OUT/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
