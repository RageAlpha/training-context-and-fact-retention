from pathlib import Path
import csv
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import t

OUT=Path(__file__).resolve().parent

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def main():
    components=read("optimizer-interventions.csv")
    validation=read("second-stream/model-results.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.6),constrained_layout=True)
    for ax,rows,keys in ((a,components,("weight","momentum","joint")),(b,validation,("equal","balanced"))):
        for dx,w,c in ((-.09,"320","#186c86"),(.09,"384","#b45527")):
            for i,k in enumerate(keys):
                vals=np.array([float(r[k] if ax is a else r["gain"]) for r in rows if r["width"]==w and (ax is a or r["scheme"]==k)])
                assert len(vals)==12
                x=i+dx
                ci=t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/len(vals)**.5
                ax.errorbar(x,vals.mean(),yerr=ci,fmt="o",color=c,capsize=4,label=f"Width {w}" if i==0 else None)
        ax.axhline(0,color=".5",lw=.8)
        ax.set_xticks(range(len(keys)),["Weight","Momentum","Both"] if ax is a else ["Equal weights","Matched questions"])
        ax.set_ylabel("Extra correct answers per 100")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color=".9",lw=.6)
        ax.set_axisbelow(True)
    a.set_title("Which part of the V update helps?")
    b.set_title("Same checkpoints, new articles")
    a.legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"v-retention.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":main()
