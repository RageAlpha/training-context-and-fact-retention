"""Compare source visibility while holding prediction positions fixed."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "prospective"
sys.path.insert(0,str(PRIOR))
from score_natural import interval, measures, output_csv, read


def main():
    rows, summaries = [], []
    lines = ["# 切口后前八次预测读哪段前文更保护旧题", "",
             "16 个模型分为两批，各有八个独立起点。每个起点用同一网页顺序训练 128 步，三条新轨迹只改变第一层八个预测位置可读取的前文。以同一起点的全隔断轨迹作参照。单位为原本已会的每百道人物题中，全程平均多答对几道。", "",
             "|切口|近段减隔断|远段减隔断|全部前文减隔断|近段减远段（配对 95% 区间）|近段优于远段的模型|",
             "|---:|---:|---:|---:|---:|---:|"]
    for cut, first in ((320,8401),(192,8501)):
        cohort = []
        for seed in range(first, first+8):
            base = read(PRIOR/"runs"/f"{seed}-320-b{cut}-d-1.json")
            ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
            a0,b0 = measures(base, ids, 128)
            row = dict(seed=seed, cut=cut, questions=len(ids), closed_accuracy=a0)
            for arm in ("near","far","all"):
                raw = read(HERE/"runs"/f"{seed}-{arm}.json")
                assert (raw["seed"],raw["arm"],raw["cut"],raw["steps"])==(seed,arm,cut,128)
                assert all(raw[k]==base[k] for k in ("batch_hashes","checkpoint"))
                assert raw["probes"]["0"]==base["probes"]["0"] and set(raw["probes"])==set(base["probes"])
                assert raw["added_links"]==(sum(127-j for j in range(8)) if arm=="all" else 128)
                a,b = measures(raw,ids,128)
                row[arm]=a-a0
                row[arm+"_bits_saved"]=b0-b
                losses=np.asarray(raw["target_losses"]).reshape(128,2)
                row[arm+"_prediction_loss_saved"]=np.mean(losses[:,1]-losses[:,0])
                row[arm+"_momentum_norm"]=np.mean([t["chosen_norm"] for t in raw["trace"]])
                assert np.isfinite(losses).all() and row[arm+"_momentum_norm"]>0
            row["difference"]=row["near"]-row["far"]
            rows.append(row)
            cohort.append(row)
        def col(k):
            return np.array([r[k] for r in cohort])
        for k in row:
            if k in ("seed","cut","questions"):
                continue
            mu,lo,hi = interval(col(k))
            summaries.append(dict(cut=cut,metric=k,mean=mu,lower=lo,upper=hi,positive=int((col(k)>0).sum())))
        diff=col("difference")
        mu,lo,hi=interval(diff)
        lines.append(f"|{cut}|{col('near').mean():+.3f}|{col('far').mean():+.3f}|{col('all').mean():+.3f}|{mu:+.3f}（{lo:+.3f} 至 {hi:+.3f}）|{sum(diff>0)}/8|")
    assert len(rows)==16
    output_csv(HERE/"paired.csv",rows)
    output_csv(HERE/"summary.csv",summaries)
    contrasts=[r for r in summaries if r["metric"]=="difference"]
    outcome = ("两批均支持近段优于远段" if all(r["lower"]>0 for r in contrasts) else
               "两批均支持远段优于近段" if all(r["upper"]<0 for r in contrasts) else
               "两批尚未一致确定哪一段更保护旧题")
    lines += ["",f"按事前规则，{outcome}。近段为切口前第 1–16 个词元，远段为第 65–80 个。两个条件各新增 128 条第一层注意力连接。位置和文本内容一起变化，两段的整体结果不能分离它们各自的作用。", "",
              "仅用前八次预测的梯度差更新第一层 V 的动量。全部前文分支也只对这八个位置开放前文。辅助表同时记录正确答案损失变化、当前八次预测的平均交叉熵下降和自然动量改变量。", "",
              "[事前方案](PLAN.md) · [逐模型数据](paired.csv) · [配对区间](summary.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()
