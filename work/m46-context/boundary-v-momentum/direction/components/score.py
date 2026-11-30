from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def main():
    rows = []
    summary = []
    for cut, first in ((320,7301),(192,6201)):
        batch = []
        for s in range(first,first+8):
            data = json.loads((HERE / "runs" / f"{s}-probes.json").read_text())["rows"]
            assert len(data) == 20
            result = dict(seed=s, cut=cut)
            for group in ("front","next"):
                points = {part:[r for r in data if r["group"]==group and r["part"]==part] for part in ("read","error")}
                for a,b in zip(points["read"],points["error"]):
                    assert a["step"] == b["step"] and abs(a["share"]+b["share"]-a["joint"]) < 1e-10
                for part in points:
                    result[group+"_"+part] = np.mean([r["share"] for r in points[part]])
                result[group+"_joint"] = np.mean([r["joint"] for r in points["read"]])
            for part in ("read","error","joint"):
                result[part] = result["front_"+part] - result["next_"+part]
            result["comparison"] = result["read"]-result["error"]
            rows.append(result)
            batch.append(result)
        for part in ("joint","read","error","comparison"):
            a=np.array([r[part] for r in batch])
            m=a.mean()
            w=t.ppf(.975,7)*a.std(ddof=1)/np.sqrt(8)
            summary.append(dict(cut=cut,part=part,mean=m,lo=m-w,hi=m+w,positive=int((a>0).sum())))
    for name, data in (("paired",rows),("summary",summary)):
        with (HERE/(name+".csv")).open("w") as f:
            out=csv.DictWriter(f,list(data[0]));out.writeheader();out.writerows(data)
    titles=dict(joint="两部分共同产生的前八优势",read="分配给第一层读取方式的部分",error="分配给反向纠错信号的部分",comparison="读取部分减纠错部分")
    lines=["# 将 V 的信号分成读取与纠错两部分","",
           "逐步重放同一隔断模型，只在测验时临时加入真实 Muon 下一步会产生的 V 权重位移。每组先跨五个共同测点平均，再以 8 个种子配对估计。单位为 bit/旧题，表示原来答对的问题上，正确答案对数概率的变化。前八指紧邻切口八个预测，参照为随后八个位置。","",
           "|切口|对比|均值|95% 种子区间|正向数|","|---:|---|---:|---|---:|"]
    for r in summary:
        lines.append(f"|{r['cut']}|{titles[r['part']]}|{r['mean']:.6f}|{r['lo']:.6f} 至 {r['hi']:.6f}|{r['positive']}/8|")
    lines+=["","两部分的交互按添加顺序平均分配，纠错信号包含实测梯度裁剪。这里比较自然幅度下旧答案的短期响应，不能直接换算成整个训练过程的正确率。","",
            "[事前方案](PLAN.md) · [逐模型结果](paired.csv)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
