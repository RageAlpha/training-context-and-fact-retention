"""Compare paired whole-trajectory retention and check all frozen controls."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / "prospective"
sys.path.insert(0,str(PRE))
from score_natural import read, measures, output_csv


def ci(values, confidence):
    a = np.array(values)
    mean = a.mean()
    hw = t.ppf((1+confidence)/2,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return mean, mean-hw, mean+hw, int((a>0).sum())


def main():
    rows, summary, audits = [], [], []
    labels = {"error":"前八只纠错相对隔断","advantage":"前八只纠错减只读取","read":"前八只读取相对隔断",
              "both":"前八两部分共同相对隔断","error_gap":"只纠错的前八减随后八","read_gap":"只读取的前八减随后八",
              "both_gap":"两部分共同的前八减随后八","gap_difference":"纠错位置优势减读取位置优势",
              "interaction":"前八联合增益减两项单独增益之和","error_end":"只纠错相对隔断的末步旧题正确数",
              "error_web":"前八只纠错相对隔断的末步网页损失差"}
    max_replay = np.zeros(2)
    for cut, first in ((320,8401),(192,8501)):
        group = []
        for seed in range(first,first+8):
            old = lambda d: read(PRE/"runs"/f"{seed}-320-b{cut}-d{d}.json")
            base = old(-1)
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
            baseline = measures(base,ids,128)
            result = dict(seed=seed,cut=cut,questions=len(ids))
            for d in (0,8):
                for source in ("read","error","both"):
                    both = source=="both"
                    path = HERE/"runs"/f"{seed}-{d}-{source}.json"
                    arm = old(d) if both else read(path)
                    if not both or seed==first:
                        new = read(path) if both else arm
                        assert len(new["trace"])==128 and len(new["probes"])==17
                        assert new["batch_hashes"]==base["batch_hashes"] and new["probes"]["0"]==base["probes"]["0"]
                        audits.append(max(max(r["applied_error"],r["closure"],r["full_error"]) for r in new["trace"]))
                        if both:
                            max_replay = np.maximum(max_replay,abs(measures(new,ids,128)-measures(arm,ids,128)))
                    label = source if d==0 else source+"_next"
                    gain = measures(arm, ids,128)-baseline
                    result[label] = gain[0]
                    result[label+"_bits"] = -gain[1]
                    result[label+"_web"] = arm["web"]["128"]-base["web"]["128"]
                    def terminal(r):
                        return (np.array(list(r["probes"]["128"]["per_fact_ok"]))[ids]=="1").mean()*100
                    result[label+"_end"] = terminal(arm)-terminal(base)
            for key in ("read","error","both"):
                result[key+"_gap"] = result[key]-result[key+"_next"]
            result.update(advantage=result["error"]-result["read"], interaction=result["both"]-result["error"]-result["read"],
                          gap_difference=result["error_gap"]-result["read_gap"])
            group.append(result)
            rows.append(result)
        for key in labels:
            confidence = .975 if key in ("error","advantage") else .95
            a,l,h,n = ci([r[key] for r in group],confidence)
            summary.append(dict(cut=cut,metric=key,label=labels[key],confidence=confidence,mean=a,lower=l,upper=h,positive=n))
    assert len(audits)==68 and max(audits)<.001 and (max_replay<=np.array([.25,.025])).all()
    output_csv(HERE/"paired.csv",rows)
    output_csv(HERE/"summary.csv",summary)
    lines=["# 在 128 步训练中单独保留切口附近的纠错信号","",
           "两批各八个三层模型，复用已有检查点与网页顺序。在正常隔断训练的基础上，每一步只把选定猜词位置的连读纠错差或读取差加入第一层 V 的动量。训练时只读网页，每 8 步正常测原来会答的旧题。共 64 条新干预和 4 条技术回放，统计单位为模型种子。","",
           "|切口|比较|均值|种子配对区间|正向种子|","|---:|---|---:|---|---:|"]
    for s in summary:
        digits = 5 if s["metric"]=="error_web" else 3
        lines.append(f"|{s['cut']}|{s['label']}|{s['mean']:.{digits}f}|{100*s['confidence']:g}% [{s['lower']:.{digits}f}, {s['upper']:.{digits}f}]|{s['positive']}/8|")
    lines += ["", "主指标为 17 次旧题测验梯形平均的正确数差，每百道起点已掌握的题计。网页项单位为每词的损失；正值表示变差。两个主对比各使用 97.5% 区间，其余区间为描述性。纠错项包含裁剪效应，两个分量各自在自身训练轨迹上演化。分解按两种加入顺序平均。","",
              f"每步分解、完整动量及实际写入的最大相对误差 {max(audits):.3g}；四条联合回放的最大全程差 {max_replay[0]:.6f} 道/百题、{max_replay[1]:.6f} bit/题。","",
              "[事前方案](PLAN.md) · [逐种子数据](paired.csv) · [全部对比](summary.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)


if __name__=="__main__":
    main()
