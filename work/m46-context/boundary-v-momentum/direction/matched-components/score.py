from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / "prospective"
sys.path.insert(0,str(PRE))
from score_natural import read, measures, output_csv


def main():
    rows, summaries = [], []
    max_match = 0.
    min_cos = 1.
    replay = np.zeros(2)
    for cut,first in ((320,8401),(192,8501)):
        batch = []
        for s in range(first,first+8):
            base = read(PRE/"runs"/f"{s}-320-b{cut}-d-1.json")
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
            row = dict(seed=s,cut=cut,questions=len(ids))
            scores, norms = {}, {}
            for source in ("error","read"):
                for length in ("error","read"):
                    arm = read(HERE/"runs"/f"{s}-{source}-{length}.json")
                    assert arm["checkpoint"]==base["checkpoint"] and arm["probes"]["0"]==base["probes"]["0"]
                    assert arm["batch_hashes"]==base["batch_hashes"] and len(arm["probes"])==17 and len(arm["trace"])==128
                    value = measures(arm,ids,128)
                    key = source+"_"+length
                    scores[key] = value[0]
                    row[key] = value[0]-measures(base,ids,128)[0]
                    row[key+"_web"] = arm["web"]["128"]-base["web"]["128"]
                    trace = arm["trace"]
                    norms[key] = np.array([r["applied"] for r in trace])
                    assert norms[key][0]==0 and np.all(norms[key][1:]>0)
                    min_cos = min(min_cos,min(r["cosine"] for r in trace))
                    if length==source:
                        old = read(HERE.parent/"long-components"/"runs"/f"{s}-0-{source}.json")
                        replay = np.maximum(replay,abs(value-measures(old,ids,128)))
                        row[source+"_natural_mean_norm"] = norms[key][1:].mean()
            for length in ("error","read"):
                err = np.max(abs(norms["error_"+length][1:]/norms["read_"+length][1:]-1))
                max_match = max(max_match,err)
                row["direction_at_"+length] = scores["error_"+length]-scores["read_"+length]
            row["direction"] = (row["direction_at_error"]+row["direction_at_read"])/2
            row["amplitude"] = ((scores["error_error"]-scores["error_read"])+(scores["read_error"]-scores["read_read"]))/2
            row["interaction"] = row["direction_at_error"]-row["direction_at_read"]
            row["natural_gap"] = scores["error_error"]-scores["read_read"]
            assert abs(row["direction"]+row["amplitude"]-row["natural_gap"])<1e-10
            rows.append(row)
            batch.append(row)
        for key in ("direction","amplitude","direction_at_error","direction_at_read","natural_gap","interaction","error_error","error_read","read_error","read_read","error_error_web","error_read_web","read_error_web","read_read_web"):
            a = np.array([r[key] for r in batch])
            mean = a.mean()
            se = a.std(ddof=1)/np.sqrt(len(a))
            w95,w90 = se*t.ppf([.975,.95],len(a)-1)
            summaries.append(dict(cut=cut,key=key,mean=mean,low=mean-w95,high=mean+w95,low90=mean-w90,
                                  high90=mean+w90,positive=int((a>0).sum())))
    assert max_match<.001 and min_cos>.9999 and (replay<=np.array([.25,.025])).all()
    output_csv(HERE/"paired.csv",rows)
    output_csv(HERE/"summary.csv",summaries)
    titles={"direction":"等幅后纠错方向减读取方向，两份时间表平均","amplitude":"固定方向后换成纠错幅度表，两种方向平均",
            "direction_at_error":"相同纠错幅度下的方向差","direction_at_read":"相同读取幅度下的方向差",
            "natural_gap":"各用自身自然幅度时的总差","interaction":"两份时间表的方向差之差"}
    lines=["# 纠错方向和读取方向采用相同的 V 改动长度","",
           "16 个已有三层模型，每个起点运行四条 128 步训练轨迹。对同一个模型、同一时刻，两个方向分别采用完全相同的实际 V 权重额外位移长度。两种幅度时间表取自该模型自然纠错和自然读取的训练回放。主指标为训练期间每百道原本答对的旧题平均多答对几道。","",
           "|切口|比较|均值，道/百题|95% 配对区间|正向种子|","|---:|---|---:|---|---:|"]
    for r in summaries:
        if r["key"] in titles:
            lines.append(f"|{r['cut']}|{titles[r['key']]}|{r['mean']:.3f}|[{r['low']:.3f}, {r['high']:.3f}]|{r['positive']}/8|")
    primary=[r for r in summaries if r["key"]=="direction"]
    positive=all(r["low"]>0 for r in primary)
    equivalent=all(r["low90"]>-.20 and r["high90"]<.20 for r in primary)
    lines += ["",f"事前判定：两个批次均支持纠错方向占优：{positive}；两个批次平均方向差均在预设 ±0.20 道内等效：{equivalent}。方向和幅度的分配以两份时间表等权；误差区间以种子为独立单位。","",
              f"64 条完整训练，32 条自然回放，32 条交换幅度。配对权重改动的最大相对长度误差 {max_match:.3g}，最小方向余弦 {min_cos:.8f}。自然回放与上轮最大全程差 {replay[0]:.6f} 道/百题、{replay[1]:.6f} bit/题。网页末步损失差列在数据表中，未设等效检验。","",
              "[事前方案](PLAN.md) · [逐种子结果](paired.csv) · [全部指标及区间](summary.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
