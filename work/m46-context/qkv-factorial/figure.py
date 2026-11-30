"""Validation gains and prospective predictions, in old questions per hundred."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent
def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))
def main():
    arms=("q","k","v","qk","qv","kv","qkv")
    colors=["#117864","#b55d14","#334c98"]
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4.1),gridspec_kw={"width_ratios":[1.45,1]})
    rows=read("condition-means.csv")
    pre={p["tag"]:p for p in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    actual=list(map(json.loads,(OUT/"results.jsonl").read_text().splitlines()))
    all_xy=[]
    for i,w in enumerate((256,320,384)):
        by={r["arm"]:r for r in rows if r["group"]==f"{w} 验证"}
        vals=[float(by[a]["mean"]) for a in arms]
        low=[v-float(by[a]["lo95"]) for a,v in zip(arms,vals)]
        high=[float(by[a]["hi95"])-v for a,v in zip(arms,vals)]
        left.errorbar(np.arange(7)+(i-1)*.20,vals,yerr=[low,high],fmt="o",ms=4,capsize=2,
                      label=f"Width {w}",color=colors[i])
        for a in arms:
            rs=[r for r in actual if r["width"]==w and r["arm"]==a]
            if not rs: continue
            x=np.mean([pre[r["tag"]]["pred"] for r in rs])
            y=np.mean([r["gain"] for r in rs])
            all_xy.extend([x,y])
            right.scatter(x,y,color=colors[i],s=34,marker=["o","s","^"][i],alpha=.8)
    lo=min(all_xy)-.25;hi=max(all_xy)+.25
    right.plot([lo,hi],[lo,hi],linestyle="--",linewidth=1,color="#737373")
    right.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Frozen prediction",ylabel="Observed group mean",
              title="Prospective predictions")
    right.set_aspect("equal")
    left.axhline(0,color="0.55",lw=.8)
    left.set_xticks(range(7),[a.upper() for a in arms])
    left.set(ylabel="Additional old answers per 100",xlabel="Components taking the cross-boundary update",
             title="Retention across 128 training steps")
    left.legend(frameon=False, fontsize=8)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="0.9",lw=.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT/"validation.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__": main()
