"""Decompose the natural near/far comparison into paired source and position contrasts."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "prospective"
sys.path.insert(0,str(PRIOR))
from score_natural import read, measures, output_csv


def interval(x, confidence):
    x = np.asarray(x)
    mu = x.mean()
    w = t.ppf((1+confidence)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return mu, mu-w, mu+w


def main():
    rows, summaries = [], []
    lines = ["# 同一段上文放近或放远", "",
             "16 个三层模型各训练四个分支，每个分支 128 步。分数为训练期间每百道原先会做的旧题多答对几道，四格均相对相同的完全隔断分支。", "",
             "|切口|近段放近|近段放远|远段放近|远段放远|", "|---:|---:|---:|---:|---:|"]
    max_replay = np.zeros(2)
    for cut,first in ((320,8401),(192,8501)):
        group = []
        for seed in range(first,first+8):
            base = read(PRIOR/"runs"/f"{seed}-320-b{cut}-d-1.json")
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
            closed = measures(base,ids,128)[0]
            row = dict(seed=seed,cut=cut,questions=len(ids))
            for origin in ("near","far"):
                for slot in ("near","far"):
                    name = origin+"_at_"+slot
                    filename = f"{seed}-{slot}.json"
                    raw = read(HERE/f"{origin}-at-{slot}"/"runs"/filename)
                    assert (raw["seed"], raw["cut"],raw["origin"],raw["arm"]) == (seed,cut,origin,slot)
                    assert all(raw[k]==base[k] for k in ("batch_hashes","checkpoint","steps"))
                    assert raw["probes"]["0"]==base["probes"]["0"] and raw["probes"].keys()==base["probes"].keys()
                    assert raw["source_checks"]==128 and raw["added_links"]==128 and len(raw["trace"])==128
                    values = measures(raw,ids,128)
                    row[name] = values[0]-closed
                    if origin == slot:
                        historical = read(HERE.parent/"prefix-source-distance"/"runs"/filename)
                        delta = abs(values - measures(historical,ids,128))
                        max_replay = np.maximum(max_replay,delta)
                        assert np.all(delta <= [.25,.025]), (seed,name,delta)
            a,b,c,d = [row[k] for k in ("near_at_near","near_at_far","far_at_near","far_at_far")]
            row.update(position_near_text=a-b,position_far_text=c-d,content_near_slot=a-c,content_far_slot=b-d,
                       position=(a-b+c-d)/2,content=(a-c+b-d)/2,interaction=(a-b)-(c-d))
            assert np.isclose(a-d,row["position"]+row["content"])
            rows.append(row)
            group.append(row)
        keys = list(group[0])[3:]
        for k in keys:
            x=[r[k] for r in group]
            confidence = .975 if k in ("position","content") else .95
            mean,lo,hi=interval(x,confidence)
            summaries.append(dict(cut=cut,effect=k,mean=mean,lower=lo,upper=hi,confidence=confidence,positive=int((np.asarray(x)>0).sum())))
        cells = [np.mean([r[k] for r in group]) for k in keys[:4]]
        lines.append("|"+str(cut)+"|"+"|".join(f"{v:.3f}" for v in cells)+"|")
    lines += ["","|切口|主效应|平均差（道/百题）|97.5% 配对区间|正向模型数|","|---:|---|---:|---:|---:|"]
    for r in summaries:
        if r["effect"] in ("position","content"):
            label = "位置：同一段放近减放远" if r["effect"]=="position" else "内容：紧邻原文减远处原文"
            lines.append(f"|{r['cut']}|{label}|{r['mean']:+.3f}|{r['lower']:+.3f} 至 {r['upper']:+.3f}|{r['positive']}/8|")
    lines += ["",f"原位分支相对历史回放的最大偏差为 {max_replay[0]:.4f} 道/百题和 {max_replay[1]:.5f} bit/题。两项主比较按事前规则校正；分项和交互的 95% 区间作描述。该实验测试第一层八个查询读取的真实内容及其旋转位置。位置干预只作用于这些查询，整篇文章和训练目标均沿用原样。", "",
              "[事前方案](PLAN.md) · [逐模型结果](paired.csv) · [主效应、分项与交互](summary.csv)"]
    assert len(rows)==16
    output_csv(HERE/"paired.csv",rows)
    output_csv(HERE/"summary.csv",summaries)
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
