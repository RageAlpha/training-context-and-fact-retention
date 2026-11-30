"""Reduce the four paired update combinations to within-seed effects."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
TOP=OUT.parent

def write_csv(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

def effects(values):
    a,b,c,d=[values[key] for key in ("00","10","01","11")]
    layer=((a-b)+(c-d))/2
    rest=((a-c)+(b-d))/2
    assert np.isclose(layer+rest,a-d)
    return dict(layer=layer,rest=rest,all=a-d,layer_minus_rest=layer-rest,
                layer_with_cut_rest=a-b,layer_with_open_rest=c-d,interaction=(a-b)-(c-d))

def interval(values):
    x=np.array(values);m=x.mean();hw=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return m,m-hw,m+hw

def analyze():
    rows=[]
    raw=[]
    max_historical_error=0
    max_alternate_error=0
    for first in (3901,1901):
        for seed in range(first,first+8):
            anchor=None
            for path in (0,1):
                r=json.loads((OUT/str(seed)/f"path{path}.json").read_text())
                old=json.loads((TOP/f"first-layer-content/{seed}/{'self' if path else 'split'}.json").read_text())
                assert (r["config"],r["fed_sha256"],r["phase2_hash"],r["val_loss"])==(old["config"],old["fed_sha256"],old["phase2_hash"],old["val_loss"])
                assert len(r["probes"])==17 and all(r["probes"][k]["per_fact_ok"]==old["probes"][k]["per_fact_ok"] for k in r["probes"])
                def maxdiff(a,b):
                    return max(np.max(np.abs(np.array(v["per_fact_bits"])-b["probes"][k]["per_fact_bits"])) for k,v in a["probes"].items())
                max_alternate_error=max(max_alternate_error,maxdiff(r,old))
                if seed>=3900:
                    native=TOP/f"fresh-layer-reading/{seed}/read{path}.json"
                elif path:
                    native=TOP/f"width320-memory-strength/upper-layer-mechanism/{seed}/read1.json"
                else:
                    native=TOP/f"prospective-320-first8/runs/m46-prospective-w320-s{seed}-k0.json"
                direct=json.loads(native.read_text())
                if r["probes"]!=direct["probes"]:
                    control=json.loads((OUT/str(seed)/f"noswap{path}.json").read_text())
                    assert r["probes"]==control["probes"] and r["fed_sha256"]==control["fed_sha256"] and r["val_loss"]==control["val_loss"]
                assert r["val_loss"]==direct["val_loss"] and all(direct["probes"][k]["per_fact_ok"]==r["probes"][k]["per_fact_ok"] for k in r["probes"])
                max_historical_error=max(max_historical_error,maxdiff(r,direct))
                ix=[i for i,b in enumerate(old["probes"]["0"]["per_fact_ok"]) if b=="1"]
                assert [s["step"] for s in r["swaps"]]==[0,32,64,96]
                for s in r["swaps"]:
                    if s["step"]==0:
                        start=(s["before"],s["conditions"],s["delta_difference_l2"],r["web_sha256"])
                        if anchor is None:anchor=start
                        else:assert start==anchor
                    ok=old["probes"][str(s["step"])]["per_fact_ok"]
                    assert sum(ok[i]=="1" for i in ix)==s["before"]["correct"]
                    for code,v in dict(before=s["before"],**s["conditions"]).items():
                        assert len(v["per_fact_bits"])==len(ix)==v["learned"]
                        np.testing.assert_allclose(v["bits"],np.mean(v["per_fact_bits"]),rtol=1e-7,atol=1e-8)
                        raw.append(dict(cohort=first,seed=seed,path=path,step=s["step"],condition=code,
                                        bits=v["bits"],correct=v["correct"],learned=v["learned"],web=v["web"]))
                    metrics={"bits":{k:v["bits"] for k,v in s["conditions"].items()},
                             "errors":{k:100*(1-v["correct"]/v["learned"]) for k,v in s["conditions"].items()},
                             "web":{k:v["web"] for k,v in s["conditions"].items()}}
                    for metric,values in metrics.items():
                        rows.append(dict(cohort=first,seed=seed,path=path,step=s["step"],metric=metric,**effects(values)))
    write_csv("conditions.csv",raw);write_csv("paired.csv",rows)
    cols=list(rows[0])[5:]
    seedrows=[]
    for seed in sorted({r["seed"] for r in rows}):
        for metric in ("bits","errors","web"):
            selected=[r for r in rows if r["seed"]==seed and r["metric"]==metric]
            assert len(selected)==8
            seedrows.append(dict(seed=seed,metric=metric,**{k:np.mean([r[k] for r in selected]) for k in cols}))
    write_csv("seeds.csv",seedrows)
    report=["# 交换一次真实更新后，哪部分让模型少忘旧题？","",
            "两批各 8 个三层、宽度 320 的既有模型。对每个模型重放两条 128 步阅读轨迹，在每条轨迹的第 0、32、64、96 步之后交换下一次更新。共 128 个配对比较时点，其中 16 个初始时点各在两条轨迹出现，合计 112 个不同的起点和批次组合。每次测四种权重组合。后续训练始终从正常轨迹恢复。","",
            "表中正值表示换用回看时的更新让指标改善。主指标为旧题正确答案负对数概率的下降，单位为 bit/答案；单步差异可在答案是否正确翻转之前出现。两个直接贡献对另一组参数的两种状态等权平均，两者精确相加等于完整收益。区间是先对每个种子内的时刻和轨迹取均值，再按八个种子计算的 95% 配对 t 区间。","",
            "|指标／更新来源|3901–3908 平均 [95% 区间]|1901–1908 平均 [95% 区间]|","|---|---:|---:|"]
    for metric,key,label in (("bits","all","完整更新"),("bits","layer","仅第一层注意力的平均贡献"),("bits","rest","其余参数的平均贡献"),("bits","layer_with_cut_rest","其余隔断，只换第一层"),("bits","layer_with_open_rest","其余回看，两种第一层的差"),("bits","layer_minus_rest","第一层贡献减其余参数贡献"),("errors","all","答对题数改善／百题，完整更新"),("errors","layer","答对题数改善／百题，第一层"),("web","all","留出网页损失下降，完整更新（nat/词元）"),("web","layer","留出网页损失下降，第一层（nat/词元）")):
        cells=[]
        for first in (3901,1901):
            v=[r[key] for r in seedrows if first<=r["seed"]<first+8 and r["metric"]==metric]
            m,l,h=interval(v)
            cells.append(f"{m:+.6f} [{l:+.6f}, {h:+.6f}]")
        report.append("|"+"|".join([label,*cells])+"|")
    report+=["","四个时刻的第一层直接贡献均值（bit/答案）；时间维度为辅助分析。","","|已完成训练步数|3901–3908|1901–1908|","|---|---:|---:|"]
    for step in (0,32,64,96):
        vals=[np.mean([r["layer"] for r in rows if r["cohort"]==c and r["step"]==step and r["metric"]=="bits"]) for c in (3901,1901)]
        report.append(f"|{step}|{vals[0]:+.6f}|{vals[1]:+.6f}|")
    report+=["",f"全部 32 条重放轨迹的词元、目标、17 次逐题正误及最终网页验证损失与此前正常阅读记录一致；逐题负对数概率按历史输出精度比较，最大偏差 {max_historical_error:.3f} bit。另与前一轮数学等价但分开计算前后半段的注意力实现核对，逐题正误相同，逐题损失的最大偏差为 {max_alternate_error:.3f} bit。对与历史原生实现逐项存在舍入差异的轨迹，另用当前引擎关闭交换探针重放，逐项相同。两个初始轨迹副本的交叉结果完全相同。","",
             "该实验能检验这一步的两个第一层注意力权重张量是否直接影响旧题得分。其余 22 个张量也包括第一层的其他参数。单步和全程多答对几道题是不同指标。"]
    (OUT/"RESULTS.md").write_text("\n".join(report)+"\n")
    print("\n".join(report))

if __name__=="__main__":analyze()
