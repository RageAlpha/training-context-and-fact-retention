from pathlib import Path
import csv
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from design import read, measures, output_csv
from score_moved import interval

def load_run(s,d):
    raw=read(HERE/"runs"/f"{s}-320-b320-d{d}.json")
    assert (raw["seed"],raw["width"],raw["cut"],raw["offset"],raw["steps"])==(s,320,320,d,128)
    assert raw["checked_forwards"]==(128 if d==-1 else 256)
    return raw

def main():
    with (HERE/"predictions.csv").open() as f:
        preds=list(csv.DictReader(f))
    rows=[]
    for p in preds:
        s,d=int(p["seed"]),int(p["offset"])
        raw,ctrl=load_run(s,d),load_run(s,-1)
        assert len(raw["trace"])==128 and len(ctrl["trace"])==0
        assert raw["probes"]["0"]==ctrl["probes"]["0"] and raw["batch_hashes"]==ctrl["batch_hashes"]
        start=ctrl["probes"]["0"]["per_fact_ok"]
        ids=np.flatnonzero(np.array(list(start))=="1")
        assert len(ids)>0
        hit,bits=measures(raw,ids,128)-measures(ctrl,ids,128)
        _,early=measures(raw,ids,16)-measures(ctrl,ids,16)
        end=[(np.array(list(r["probes"]["128"]["per_fact_ok"]))[ids]=="1").mean()*100 for r in (raw,ctrl)]
        rows.append(dict(seed=s,offset=d,questions=len(ids),hit=hit,bits=-bits,early=-early,endpoint=end[0]-end[1],
                         web=raw["web"]["128"]-ctrl["web"]["128"],reconstruction=max(
                         max(x["split_err"],x["clip_err"],x["full_err"]) for x in raw["trace"]),
                         **{k:float(p[k]) for k in ("near","far","relative","two_groups","absolute","constant","zero")}))
    assert len(rows)==32 and max(r["reconstruction"] for r in rows)<.001
    output_csv(HERE/"paired-results.csv",rows)
    def vals(k,d):
        return np.array([r[k] for r in sorted(rows,key=lambda r:r["seed"]) if r["offset"]==d])
    lines=["# 换新模型和新文章后，再移动切口","",
        "新训练 8 个宽 320 的三层人物模型，每个检查点运行 5 条相同输入顺序的继续训练（40 条，每条 128 步）。切口移到位置 320。主分析测试每个模型起点答对的全部人物题。8 个模型是统计上的独立重复。","",
        "|切口后的猜词位置|事前预测，道/百题|实际多答对，道/百题|正确答案损失改善，bit/题|前 16 步损失改善，bit/题|",
        "|---|---:|---:|---:|---:|"]
    for d in (0,8,24,64):
        lines.append(f"|第 {d+1}–{d+8} 次|{vals('relative',d)[0]:+.2f}|{interval(vals('hit',d),digits=2)}|{interval(vals('bits',d))}|{interval(vals('early',d))}|")
    diff=vals("hit",0)-vals("hit",64)
    lines += ["",f"预设的主对比为靠近切口的八次与远处八次之间的全程正确率差，得到 {interval(diff,digits=2)} 道/百题，{sum(diff>0)}/8 个种子为正。表格与主对比区间以八个种子计算（95% 配对 t）。每个模型起点纳入 {min(r['questions'] for r in rows)}–{max(r['questions'] for r in rows)} 道题。","","## 完全留出的数值预测","",
        f"宽 320 的历史资料给出 N={rows[0]['near']:.4f}、F={rows[0]['far']:.4f}。半衰距离 8 在运行前指定。均用这八个新种子的 32 项干预收益评分；每个模型的 4 项共用隔断对照。","",
        "|预测方法|MAE，道/百题|RMSE，道/百题|R²|相对指数的 MAE 差 [95%]|","|---|---:|---:|---:|---:|"]
    names=dict(relative="随切口移动的指数",two_groups="只分近处与其余位置",absolute="以旧中点为中心",constant="同宽度历史近远均值",zero="猜零")
    y=np.array([r["hit"] for r in rows])
    for k,label in names.items():
        err=np.array([r[k]-r["hit"] for r in rows])
        diffs=[np.mean([abs(r[k]-r["hit"])-abs(r["relative"]-r["hit"]) for r in rows if r["seed"]==s]) for s in range(7301,7309)]
        lines.append(f"|{label}|{abs(err).mean():.3f}|{np.sqrt(np.mean(err**2)):.3f}|{1-err@err/np.sum((y-y.mean())**2):.3f}|{interval(diffs)}|")
    lines += ["",f"切口后近八的末步正确率增益为 {interval(vals('endpoint',0),digits=2)} 道/百题；近八的末步网页损失变化为 {interval(vals('web',0),digits=5)}。正的网页损失差代表网页预测变差。各项分解、裁剪与动量重建的最大相对误差为 {max(r['reconstruction'] for r in rows):.2e}。",
        "新模型、人物题与文档样本均独立于公式定标。两套样本仍来自同一 FineWeb-Edu 来源；只有这一种架构、优化器及一个长程新切口接受这轮独立验证。独立轮用本模型所有已会题；第一轮使用两宽度都掌握的题，两个批次的收益不宜直接相减。","",
        "[方案](PLAN.md) · [事前预测](predictions.csv) · [每个种子的结果](paired-results.csv) · [文章抽样核查](schedules.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
