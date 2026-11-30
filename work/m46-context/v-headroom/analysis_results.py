"""Paired inference on fresh model seeds, threshold decomposition and intervention audit."""
import csv
import json
import itertools
import numpy as np
from experiment_v2 import path,measures
from setup import OUT,job,TEST,WIDTHS,common,stream,base_dir,paths,trunk
from analyze import stats,write_csv
from subgroups import area,trajectory

def series(raw,ix):
    return np.array([raw["margins"][str(i)] for i in range(0,129,8)])[:,ix]

def averaged(x):
    return area(x.mean(axis=1))

def parts(m,n,d,e):
    # Difference of threshold-crossing effects, symmetrically varying baseline and shift.
    def gain(b,x):return 100*averaged(((b+x)>0).astype(float)-(b>0))
    mm,mn,nm,nn=gain(m,d),gain(m,e),gain(n,d),gain(n,e)
    return ((mm+mn-nm-nn)/2,(mm+nm-mn-nn)/2)

def interval(x,coverage=.95):
    return tuple(float(v) for v in stats(np.asarray(x),coverage))

def show(x,coverage=.95):
    m,l,h=interval(x,coverage)
    return f"{m:+.2f} [{l:+.2f}, {h:+.2f}]"

def confidence(raw,ix):
    return np.mean(100*2.**-np.array(raw["probes"]["0"]["per_fact_bits"])[ix])

def main():
    selected=job.load(OUT/"selection.json")
    entries=[]; contrasts=[]; diagnostics=[]; replays=[]; predrows=[]
    pred={(p["seed"],p["width"],p["condition"]):p for p in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    for s in TEST:
        ix=common(s); expected=stream(s)
        for stage in ("original","matched"):
            m={};v={};sc={}
            for w in WIDTHS:
                d=0 if stage=="original" else selected["doses"][str(w)]
                arms=("none","v") if stage=="original" else ("none","weight","momentum","v")
                branch={a:job.load(path(w,s,d,a)) for a in arms}
                base=branch["none"]
                assert all((r["fed_sha256"],r["phase2_hash"])==expected and r["probes"]["0"]==base["probes"]["0"] for r in branch.values())
                assert all(r["config"]==base["config"] and r["dose"]==d and r["arm"]==a for a,r in branch.items())
                assert all(r["config"]["mlr"]*r["config"]["glrx"]==.001 for r in branch.values())
                for a,r in branch.items():
                    assert len(r["swap_norms"])==(0 if a=="none" else 128)
                    assert np.all(np.isfinite(series(r,ix)))
                m[w]=series(base,ix); v[w]=series(branch["v"],ix)-m[w]
                base_score=area(trajectory(base,ix))
                gains={a:area(trajectory(r,ix))-base_score for a,r in branch.items()}
                rescue=100*averaged((m[w]<=0)&(m[w]+v[w]>0))
                harm=100*averaged((m[w]>0)&(m[w]+v[w]<=0))
                np.testing.assert_allclose(rescue-harm,gains["v"],atol=1e-9)
                best=branch["v"]
                sc[w]=dict(seed=s,width=w,stage=stage,dose=d,n=len(ix),start_prob=confidence(base,ix),
                           start_ok=100*np.mean(m[w][0]>0),control=base_score,gain=gains["v"],
                           rescued=rescue,lost=harm,margin_shift=averaged(v[w]),web=best["val_loss"]-base["val_loss"])
                entries.append(sc[w])
                if stage=="matched":
                    replays.append(dict(seed=s,width=w,weight=gains["weight"],momentum=gains["momentum"],joint=gains["v"],
                          interaction=gains["v"]-gains["weight"]-gains["momentum"],weight_minus_momentum=gains["weight"]-gains["momentum"]))
                p=pred[s,w,stage];assert p["written"]<best["started"]
                predrows.append(dict(seed=s,width=w,stage=stage,dose=d,truth=gains["v"],**{k:p[k] for k in ("width_prediction","headroom_prediction")}))
            diff={k:sc[320][k]-sc[384][k] for k in ("start_prob","start_ok","control","gain")}
            contrasts.append(dict(seed=s,stage=stage,**diff))
            for norm in ("native","standardized"):
                scales={w:np.std(m[w],axis=1,keepdims=True) if norm=="standardized" else 1. for w in WIDTHS}
                b,j=parts(m[320]/scales[320],m[384]/scales[384],v[320]/scales[320],v[384]/scales[384])
                np.testing.assert_allclose(b+j,diff["gain"],atol=1e-9)
                diagnostics.append(dict(seed=s,stage=stage,units=norm,baseline_margin=b,induced_shift=j,total=b+j))
    for file,rows in (("model-results.csv",entries),("width-differences.csv",contrasts),("margin-decomposition.csv",diagnostics),
                      ("optimizer-interventions.csv",replays),("prediction-results.csv",predrows)):
        write_csv(OUT/file,rows)

    lines=["# 先把旧题练习程度配平，再拆开 V 的更新","",
           "比较 12 对新训练的三层模型，种子 5101–5112。每对共享人物题、完整网页训练顺序及目标，所有种子独立生成初始权重和事实；验证种子之间网页文档互斥。固定每种子两种宽度在复习前共同答对的题，阅读前后始终用这些题打分。增益是 128 步内每百道旧题平均多答对的数量，使用 17 次等间隔测量。","",
           f"校准使用另外四对已有模型，只用隔断分支，在 0、1、2、4、8 次中选出宽 320 的 {selected['doses']['320']} 次、宽 384 的 {selected['doses']['384']} 次额外复习。同一宽度下成对的副本在开始读网页时使用相同的优化器状态。","",
           "|起点|宽度|起点正确答案平均概率 %|起点正确率 %|隔断全程均分|V 增益 [95% 区间]|救回 / 损失|网页损失差|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    def col(rows,k,**filters):
        return np.array([r[k] for r in rows if all(r[p]==x for p,x in filters.items())])
    for stage,label in (("original","未经复习"),("matched","校准剂量")):
        for w in WIDTHS:
            def vals(k):return col(entries,k,stage=stage,width=w)
            lines.append(f"|{label}|{w}|{vals('start_prob').mean():.2f}|{vals('start_ok').mean():.2f}|{vals('control').mean():.2f}|{show(vals('gain'))}|{vals('rescued').mean():.2f} / {vals('lost').mean():.2f}|{vals('web').mean():+.5f}|")
    lines.extend(["","## 两组是否真的配平","",
        "|宽 320 减 384|起点信心差 [90%]|隔断分差 [90%]|V 收益差 [95%]|V 收益差 [90%]|","|---|---:|---:|---:|---:|"])
    for stage in ("original","matched"):
        st=lambda k: col(contrasts,k,stage=stage)
        lines.append(f"|{stage}|{show(st('start_prob'),.90)}|{show(st('control'),.90)}|{show(st('gain'))}|{show(st('gain'),.90)}|")
    match=all(interval(col(contrasts,k,stage="matched"),.90)[1]>-epsilon and interval(col(contrasts,k,stage="matched"),.90)[2]<epsilon for k,epsilon in (("start_prob",4),("control",3)))
    lines.append("\n事前的两个等效门槛（起点概率 ±4 个百分点、隔断均分 ±3 道）"+("均通过。" if match else "未全部通过。此时剂量对比不能排除基线遗忘空间的解释。"))
    for w in WIDTHS:
        if not selected["doses"][str(w)]:continue
        g=lambda k:col(entries,k,stage="matched",width=w)-col(entries,k,stage="original",width=w)
        lines.append(f"\n同一宽度 {w} 和同一初始模型，额外复习对隔断成绩的作用为 {show(g('control'))} 道，对 V 增益的作用为 {show(g('gain'))} 道。复习干预同时改变参数、原题置信度和后续训练状态。")
    lines.extend(["","## 两种可分开操作的更新","",
            "两个候选从同一个分支状态起步。权重指 V 当步更新后的参数；动量指该步之后保留给后续步骤使用的 Muon 历史梯度状态。每行给出单独干预相对隔断的 97.5% 配对区间。两者都改减去两个单独效应是交互项。","","|宽度|只给 V 当步权重|只给 V 动量|两者都给|交互项 [95%]|权重减动量 [95%]|","|---|---:|---:|---:|---:|---:|"])
    for w in WIDTHS:
        x=lambda k:col(replays,k,width=w)
        lines.append(f"|{w}|{show(x('weight'),.975)}|{show(x('momentum'),.975)}|{show(x('joint'))}|{show(x('interaction'))}|{show(x('weight_minus_momentum'))}|")
    lines.extend(["","## 答对率差在分数上出在哪里","",
        "每道题取正确答案各词胜过最强错误词的最小分差。分差跨过零就改变对错。用两种宽度同一题、同时点的隔断分差与 V 带来的分差改变交叉计算，再平均两种替换顺序。两项加起来严格等于观察到的 V 增益差。该分解解释测量出的分数，不证明这些分数可以在真实网络间移植。标准化版本把每个模型、每个时点的分差和增量都除以共同旧题隔断分差的标准差。","","|起点|计量方式|原本离答错有多远 [95%]|V 导致的分数移动不同 [95%]|合计|","|---|---|---:|---:|---:|"])
    for stage,norm in itertools.product(("original","matched"),("native","standardized")):
        xx=lambda k:col(diagnostics,k,stage=stage,units=norm)
        lines.append(f"|{stage}|{norm}|{show(xx('baseline_margin'))}|{show(xx('induced_shift'))}|{xx('total').mean():+.2f}|")
    lines.extend(["","## 预测核对","",
        "两个数值基线均用校准数据生成预测，先于新分支结果冻结。一个基线沿用各宽度的历史收益，另一个把校准隔断遗忘量乘以共同的挽回比例。只在两边剂量有变化时才是新起点；合并评分去掉相同训练分支的重复。"])
    unique=list({(r["seed"],r["width"],r["dose"]):r for r in predrows}.values())
    for k in ("width_prediction","headroom_prediction"):
        y=col(unique,"truth");p=col(unique,k);err=np.abs(y-p).mean();r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum()
        lines.append(f"\n{k} 对 {len(y)} 条不同的 V 轨迹，R² 为 {r2:.3f}，平均绝对误差 {err:.3f} 道。")
    lines.extend(["","所有区间按种子配对。连续分差、概率、准确率的分析指标不同。结论限定于两种小模型、此学习率、Muon、合成人物题和这一类网页。宽度变化伴随头数与前馈维数变化。","",
                  "[事前方案](PLAN.md) · [冻结剂量](selection.json) · [逐模型数据](model-results.csv) · [更新干预](optimizer-interventions.csv) · [逐种子分解](margin-decomposition.csv)"])
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

if __name__=="__main__":main()
