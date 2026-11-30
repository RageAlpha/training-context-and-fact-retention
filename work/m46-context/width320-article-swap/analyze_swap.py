import csv
import hashlib
import json
import subprocess
import sys
from statistics import mean

import numpy as np
from scipy.stats import t
from paths import OUT, TOP, PAIRS, KS, read, branch, trunk, schedule, tag

def interval(x,level=.95):
    avg=float(np.mean(x))
    half=t.ppf((1+level)/2,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return avg,avg-half,avg+half

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def audit():
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        _,h,rel=line.split()
        assert hashlib.sha256((TOP/rel).read_bytes()).hexdigest()==h
    corpus=np.memmap(TOP/"residual-positions/engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
    predictions={r["tag"]:r for r in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    actual={r["tag"]:r for r in map(json.loads,(OUT/"results.jsonl").read_text().splitlines())}
    assert predictions.keys()==actual.keys() and len(actual)==32
    rows=[]
    for a,b in PAIRS:
        for d in (a,b):
            chunks=np.load(schedule(d)); assert chunks.shape==(128,8)
            ch,fh=hashlib.sha256(),hashlib.sha256()
            for starts in chunks:
                tokens=corpus[starts[:,None]+np.arange(513)].astype(np.int64)
                assert not (tokens==0).any()
                ch.update(tokens.tobytes())
                fh.update(tokens[:,:-1].tobytes());fh.update(tokens[:,1:].tobytes())
            for m in (a,b):
                tr=read(trunk(m))
                cfg=tr["config"]
                assert (cfg["seed"],cfg["fseed"],cfg["d_model"],cfg["n_layers"],cfg["lr"]*cfg["glrx"])==(m,m,320,3,.001)
                for k in KS:
                    raw=read(branch(m,d,k))
                    assert (raw["phase2_hash"],raw["fed_sha256"])==(ch.hexdigest(),fh.hexdigest())
                    assert raw["config"]==cfg and raw["probes"]["0"]==tr["probes"]["0"]
                    assert (raw["route"],raw["midpoint_cut"],raw["prefix_mode"],raw["omit"])==("plain",k==0,"split" if not k else "continuous","none")
                    assert (raw["window"],raw["training_span"],raw["training_rows"],raw["device"])==(128,512,8,"cuda")
                    p=raw["probes"];assert set(p)==set(map(str,range(0,129,8)))
                    flags=[p[str(i)]["per_fact_ok"] for i in range(0,129,8)]
                    assert all(len(f)==320 and set(f)<={"0","1"} for f in flags)
                    ix=[i for i,c in enumerate(flags[0]) if c=="1"]
                    n=[sum(f[i]=="1" for i in ix) for f in flags]
                    val=100*(n[0]+n[-1]+2*sum(n[1:-1]))/(32*len(ix))
                    if m!=d:
                        j=tag(m,d,k)
                        assert raw["tag"]==j and raw["article_seed"]==d
                        assert predictions[j]["written"]<raw["started"]<raw["finished"]==actual[j]["finished"]
                        np.testing.assert_allclose(val,actual[j]["retention"],atol=1e-10,rtol=0)
                    rows.append(dict(pair=a,model=m,articles=d,k=k,learned=len(ix),retention=val))
    assert len(rows)==64
    return rows

def main():
    rows=audit()
    save("branches.csv",rows)
    y={(r["model"],r["articles"],r["k"]):r["retention"] for r in rows}
    gain={(m,d):v-y[m,d,0] for (m,d,k),v in y.items() if k==256}
    jobs={r["tag"]:r for r in map(json.loads,(OUT/"jobs.jsonl").read_text().splitlines())}
    blocks=[]
    arms=[]
    for a,b in PAIRS:
        aa,ab,ba,bb=[gain[x] for x in ((a,a),(a,b),(b,a),(b,b))]
        model=(ba-aa+bb-ab)/2; doc=(ab-aa+bb-ba)/2
        np.testing.assert_allclose(model+doc,bb-aa)
        errors=[]
        for m,d in ((a,b),(b,a)):
            j=jobs[tag(m,d,256)]
            np.testing.assert_allclose([j["gain_from_model"],j["gain_from_articles"]],[gain[m,m],gain[d,d]])
            errors.append((abs(gain[m,d]-j["gain_from_model"]),abs(gain[m,d]-j["gain_from_articles"])))
            arms.append(dict(model=m,articles=d,observed_gain=gain[m,d],model_forecast=j["gain_from_model"],article_forecast=j["gain_from_articles"]))
        e,f=np.mean(errors,axis=0)
        blocks.append(dict(pair=a,aa=aa,ab=ab,ba=ba,bb=bb,model=model,articles=doc,
                           interaction=(bb-ba)-(ab-aa),model_minus_articles=model-doc,
                           model_mae=e,article_mae=f,mae_difference=e-f))
    save("paired.csv",blocks);save("transfer.csv",arms)
    lines=["# 同一宽度下交换文章的结果","","两个批次各 8 个宽度 320 的模型，按事先固定的顺序配成 8 对。每一对的两个模型都读两份文章，每次比较从同一模型和优化器起点出发的正常连续读法与中点隔断读法。指标为每百道起点已会题在继续训练期间平均多答对的题数。","",
           "| 模型起点 | 新文章 | 连续相比隔断的平均收益 |","|---|---|---:|"]
    for x,m,d in (("aa","第一批","第一批"),("ab","第一批","第二批"),("ba","第二批","第一批"),("bb","第二批","第二批")):
        lines.append(f"|{m}|{d}|{mean(r[x] for r in blocks):.3f}|")
    lines+=["","| 配对比较 | 平均差 | 95% t 区间 |","|---|---:|---:|"]
    labels={"model":"只换模型起点的平均差（第二批减第一批）","articles":"只换文章的平均差（第二批减第一批）",
            "interaction":"换文章带来的收益变化在两批起点之间的差","model_minus_articles":"起点差减文章差",
            "mae_difference":"按起点预测的绝对误差减按文章预测的绝对误差"}
    for key,title in labels.items():
        m,lo,hi=interval([r[key] for r in blocks])
        lines.append(f"|{title}|{m:+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
    _,lo,hi=interval([r["articles"] for r in blocks],.90)
    lines+=["",f"文章平均差的 90% t 区间 [{lo:+.3f}, {hi:+.3f}]，是否落在预设 ±1 道界内：{'是' if -1<lo and hi<1 else '否'}。",
            f"16 个交换组合中，依同一个模型的原收益预测，MAE 为 {mean(r['model_mae'] for r in blocks):.3f}；依同一批文章的原收益预测，MAE 为 {mean(r['article_mae'] for r in blocks):.3f}。"]
    pred={r["tag"]:r["pred"] for r in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    actual=[r for r in rows if r["model"]!=r["articles"]]
    vals=np.array([r["retention"] for r in actual])
    resid=np.array([r["retention"]-pred[tag(r["model"],r["articles"],r["k"])] for r in actual])
    r2=1-sum(resid**2)/sum((vals-vals.mean())**2);mae=np.mean(abs(resid))
    score=subprocess.check_output([sys.executable,str(TOP.parents[1]/"fit/prereg.py"),"score","--pred",str(OUT/"predictions.jsonl"),"--results",str(OUT/"results.jsonl")],text=True)
    assert f"= {r2:.4f}   MAE {mae:.4f}   n=32   pending 0" in score
    (OUT/"score2.txt").write_text(score)
    lines+=["",f"原公式对本轮 32 个新分支绝对成绩的 Score 2 为 {r2:.4f} R²，绝对误差平均 {mae:.3f} 道。32 个历史分支用于交叉对照。全部 64 条分支已逐一核对实际输入和目标、保存的起点、读法、17 个测试时刻与保留率。各比较的统计单位均为 8 对，区间未作多重调整。","",
            "两批起点包含学到的人物事实、初始化、优化器状态与当时已会题目的难度组成；本实验不能单独估计这些起点因素。每个起点只尝试了两套文章，同一语料的这些采样不能代表所有文章类型。"]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    main()
