"""Describe the width gap for each optimizer intervention, including temporal profiles."""
from setup import OUT,job,TEST,WIDTHS,common
from experiment_v2 import path
from analyze import write_csv
from analysis_results import show,series
from subgroups import trajectory,area
import numpy as np

def main():
    selected=job.load(OUT/"selection.json")["doses"]
    rows=[]; pairs=[]
    for s in TEST:
        ix=common(s)
        for w in WIDTHS:
            dose=selected[str(w)]
            refs={a:job.load(path(w,s,dose,a)) for a in ("none","weight","momentum","v")}
            baseline=refs["none"]
            vals={}
            for a,r in refs.items():
                c=trajectory(r,ix)-trajectory(baseline,ix)
                b=np.array([np.mean(np.array(baseline["probes"][str(i)]["per_fact_bits"])[ix]-
                                      np.array(r["probes"][str(i)]["per_fact_bits"])[ix]) for i in range(0,129,8)])
                vals[a]=area(c)
                rows.append(dict(width=w,seed=s,arm=a,early=area(c[:9]),late=area(c[8:]),full=area(c),
                                 bit_gain=area(b),margin_shift=area((series(r,ix)-series(baseline,ix)).mean(axis=1))))
            pairs.append(dict(width=w,seed=s,W=vals["weight"],M=vals["momentum"],both=vals["v"],
                              I=vals["v"]-vals["weight"]-vals["momentum"]))
    write_csv(OUT/"component-time.csv",rows)
    table=[]; txt=["# 同一更新实验中的宽度差","",
          "宽度差用宽 320 减宽 384。将联合增益分为当步权重替换、历史动量替换及两者的交互项，前两项均从同一隔断候选起算。下列区间是探索性的单项配对 95% t 区间。","","|组成|宽度差，每百题|","|---|---:|"]
    for key,title in (("W","只换当步权重"),("M","只换累积动量"),("I","交互项"),("both","联合增益")):
        diff=[]
        for s in TEST:
            two=[next(r[key] for r in pairs if (r["width"],r["seed"])==(w,s)) for w in WIDTHS]
            diff.append(two[0]-two[1])
            table.append(dict(seed=s,component=key,difference=diff[-1]))
        txt.append(f"|{title}|{show(diff)}|")
    txt.extend(["","检查当前时段内收益从哪里出现。下表各项均为相对于同一起点隔断分支的组均值。","","|宽度|干预|前 64 步|后 64 步|正确答案负 log2 概率下降|最弱答案词分差增加|","|---:|---|---:|---:|---:|---:|"])
    for w in WIDTHS:
        for a in ("weight","momentum","v"):
            group=[r for r in rows if r["width"]==w and r["arm"]==a]
            vals=[np.mean([r[k] for r in group]) for k in ("early","late","bit_gain","margin_shift")]
            txt.append("|"+str(w)+"|"+a+"|"+"|".join(f"{v:+.3f}" for v in vals)+"|")
    write_csv(OUT/"component-gap.csv",table)
    (OUT/"COMPONENTS.md").write_text("\n".join(txt)+"\n")

if __name__=="__main__":main()
