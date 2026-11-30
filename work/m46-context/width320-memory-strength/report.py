import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from history import OUT,arrays,prec,interval
from paths import NEW, TOP, diagonal,read,trunk

def check_equal(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: check_equal(x[key],y[key])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for a,b in zip(x,y):check_equal(a,b)
    elif torch.is_tensor(x): assert torch.equal(x,y)
    elif isinstance(x,np.ndarray):np.testing.assert_array_equal(x,y)
    else: assert x==y

def states(seed):
    def state(p):return torch.load(p,weights_only=False,map_location="cpu")
    src=state(trunk(seed).with_suffix(".pt"))
    for arm in (0,1):
        ch=state(OUT/str(seed)/f"replica-{arm}.pt")
        assert ch.keys()==src.keys()
        for k in src:
            if k!="model":check_equal(src[k],ch[k])
        assert any(not torch.equal(v,ch["model"][k]) for k,v in src["model"].items())
def summarize():
    hist=read(OUT/"history.json")
    rows=[]
    total=0
    for seed in range(1901,1909):
        states(seed)
        orig=read(trunk(seed))["probes"]["0"]
        halves=read(OUT/str(seed)/"assignment.json")
        assert not set(halves[0])&set(halves[1]) and len(halves[0])==len(halves[1])
        allids=np.array(sorted(halves[0]+halves[1]))
        assert all(orig["per_fact_ok"][i]=="1" for i in allids)
        total+=len(allids)
        old={k:read(diagonal(seed,k)) for k in (0,256)}
        raw={(part,k):read(OUT/str(seed)/f"replica-{part}-k{k}.json") for part in (0,1) for k in (0,256)}
        record=dict(seed=seed,n=len(allids))
        for part in (0,1):
            for k in (0,256):
                r=raw[part,k]; control=old[k]
                assert r["probes"]["0"]==raw[part,0]["probes"]["0"]
                assert (r["fed_sha256"],r["phase2_hash"])==(control["fed_sha256"],control["phase2_hash"])
                for key in ("window","training_span","training_rows","midpoint_cut","omit","prefix_mode","route","device"):
                    assert r[key]==control[key]
                assert r["config"]==dict(control["config"],gckpt=str(OUT/str(seed)/f"replica-{part}.pt"))
                assert set(r["probes"])==set(map(str,range(0,129,8)))
        for group in ("review","other","original"):
            pieces=[]
            for part,ids in enumerate(halves):
                arms=old if group=="original" else {k:raw[part if group=="review" else 1-part,k] for k in (0,256)}
                pre=arms[0]["probes"]["0"]
                keep=[arrays(arms[k]["probes"],ids) for k in (0,256)]
                pieces.append(np.array([prec(pre,ids),[int(pre["per_fact_ok"][i]) for i in ids],*keep]))
            vals=np.concatenate(pieces,axis=1).mean(axis=1)
            for key,v in zip(("prob","start_ok","cut","full"),vals):
                record[group+"_"+key]=v*(100 if key in ("prob","start_ok") else 1)
            record[group+"_gain"]=vals[3]-vals[2]
        rows.append(record)
    with (OUT/"intervention-pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def vect(label):return np.array([r[label] for r in rows])
    def fmt(x):
        v,lo,hi=interval(x);return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    lines=["# 旧题起点把握与回看收益","","## 在已有模型上做留组预测","",
           "16 个起点、32 个模型与文章组合、两种读法。每次整组留出两份模型起点和两套文章，8 折覆盖所有记录；每个模型仅使用读网页前的信息。完整正确答案的起点概率先按题计算，再对各自起点已会题取平均。","",
           "|预测目标|原冻结公式 MAE|训练折均值 MAE|均值加起点把握 MAE|","|---|---:|---:|---:|"]
    for key,lab in (("split","隔断成绩"),("full","连续成绩"),("gain","连续减隔断")):
        lines.append("|"+lab+"|"+"|".join(f"{v:.2f}" for v in hist[key]["mae_original_mean_conf"])+"|")
    lines+=["",f"收益误差相对训练均值的改善（正值为改善）为 {hist['gain']['improvement_ci'][0]:.2f} 道，95% 区间 [{hist['gain']['improvement_ci'][1]:.2f}, {hist['gain']['improvement_ci'][2]:.2f}]。历史数据未触发事先指定的新起点预测检验。","",
            "|同一模型内部的题目分组|隔断|连续|回看收益|","|---|---:|---:|---:|"]
    for label,vals in zip(("最没把握的三分之一","中间三分之一","最有把握的三分之一"),hist["thirds_weak_to_strong"]):
        lines.append("|"+label+"|"+"|".join(f"{v:.2f}" for v in vals)+"|")
    lines+=["","## 随机分配复习的同题对照","",f"复用 1901–1908 八个宽度 320 起点，合计 {total} 个种子与旧题组合。题目和分析分母由复习前资料确定。每道题的受复习与未受复习结果来自两个做等量复习的模型副本。原模型同题也列出，作为描述性参考。数值按种子等权。","",
            "|相同的起初已会旧题|读文章前给完整答案的概率（%）|读文章前答对率（%）|隔断成绩|连续成绩|回看收益|","|---|---:|---:|---:|---:|---:|"]
    for key,label in (("original","原模型"),("other","副本复习其他题"),("review","副本复习这道题")):
        lines.append("|"+label+"|"+"|".join(f"{vect(key+'_'+k).mean():.2f}" for k in ("prob","start_ok","cut","full","gain"))+"|")
    lines+=["","同一道题得到复习相比复习其他题的逐种子配对差，单位为百分点，各比较使用单项 95% t 区间。",""]
    for key,label in (("prob","初始完整答案概率"),("cut","隔断成绩"),("full","连续成绩"),("gain","回看收益")):
        delta=vect("review_"+key)-vect("other_"+key)
        lines.append(f"- {label} {fmt(delta)}，{int(sum(delta>0))} 个正值、{int(sum(delta<0))} 个负值。")
    lines+=["",f"复习对应的回看收益与原模型之差 {fmt(vect('review_gain')-vect('original_gain'))}；复习其他题对应的收益与原模型之差 {fmt(vect('other_gain')-vect('original_gain'))}。","",
            "全部 32 个新分支均核对了同一文章输入与目标、初始探针、模型配置与可见前文的设置。两个复习副本从同一权重开始，继续训练时的优化器和随机状态与原检查点逐项一致。收益按每个模型的 17 个测试点梯形平均。对复习分配可以作因果解释；复习同时改变权重和表征，置信度本身及其与种子间总收益的关系仍须独立识别。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[-12:]))
if __name__=="__main__":
    torch.set_num_threads(2)
    summarize()
