"""Exploratory check of a ceiling explanation on identical old questions."""
import numpy as np
from analyze import OUT, job, write_csv, stats
from subgroups import area, trajectory
from width_test import WIDTHS, SEEDS, DIR, rows_path

def main():
    rows=[]
    for s in SEEDS:
        base={w:job.load(rows_path(w,s,"none")) for w in WIDTHS}
        raw={w:job.load(rows_path(w,s,"v")) for w in WIDTHS}
        common=np.flatnonzero(np.logical_and.reduce([np.array(list(b["probes"]["0"]["per_fact_ok"]))=="1" for b in base.values()]))
        bits={w:np.array(b["probes"]["0"]["per_fact_bits"]) for w,b in base.items()}
        for tol in (None,.25,.5):
            ix=common if tol is None else common[np.abs(bits[320][common]-bits[384][common])<=tol]
            if not len(ix): continue
            for w in WIDTHS if tol is None else (320,384):
                baseline=area(trajectory(base[w],ix))
                gain=area(trajectory(raw[w],ix))-baseline
                rows.append(dict(width=w,seed=s,subset="all" if tol is None else str(tol),n=len(ix),
                                 initial_bits=bits[w][ix].mean(),control=baseline,gain=gain,
                                 headroom=100-baseline))
    write_csv(DIR/"confidence-matching.csv",rows)
    text=["# 旧题原本掌握程度的探索性检查","",
          "用四种宽度起初都答对的同一批题，先看中间隔断时还剩多少提升空间。下表每个种子等权；挽回比例用平均增益除以平均可提升空间。","","|宽度|隔断全程均分|可提升空间|V 增益|挽回比例|","|---:|---:|---:|---:|---:|"]
    for w in WIDTHS:
        g=[r for r in rows if r["width"]==w and r["subset"]=="all"]
        means=[np.mean([r[k] for r in g]) for k in ("control","headroom","gain")]
        text.append(f"|{w}|{means[0]:.2f}|{means[1]:.2f}|{means[2]:+.2f}|{100*means[2]/means[1]:.1f}%|")
    text.extend(["","再比较宽 320 和 384，只保留同一道题在起点的正确答案负 log2 概率相差不超过指定阈值的情况。表中效应是 320 的 V 增益减去 384 的 V 增益，单位为每百道。阈值与结果属于事后分析，部分种子仅有少量满足条件的题。","",
                 "|容许相差 bit|种子数|每种子题数范围|平均差 [配对 95% 区间]|","|---:|---:|---:|---:|"])
    for tol in (".25",".5"):
        key=str(float(tol))
        g={(r["width"],r["seed"]):r for r in rows if r["subset"]==key}
        seeds=[s for s in SEEDS if (320,s) in g and (384,s) in g]
        q=[g[320,s]["n"] for s in seeds]
        v=[g[320,s]["gain"]-g[384,s]["gain"] for s in seeds]
        m,lo,hi=stats(v,.95)
        text.append(f"|{key}|{len(seeds)}|{min(q)}–{max(q)}|{m:+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    (DIR/"CONFIDENCE.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":main()
