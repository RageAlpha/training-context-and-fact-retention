import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent

def load(path):
    with path.open() as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]

def estimates(rows, offsets, metric, filters):
    groups=[[r[metric] for r in rows if r["offset"]==d and all(r[k]==v for k,v in filters.items())] for d in offsets]
    assert all(len(g)==8 for g in groups)
    return [np.mean(g) for g in groups],[np.std(g,ddof=1)*t.ppf(.975,7)/np.sqrt(8) for g in groups]

def main():
    primary=load(HERE/"paired-results.csv")
    fresh=load(HERE/"independent/paired-results.csv")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),constrained_layout=True)
    near=[0,8,64]
    for (cut,marker,off) in ((128,"o",-0.7),(192,"s",0.7)):
        # Collapse widths within seed before computing intervals.
        rows=[]
        for s in range(6201,6209):
            for d in near:
                v=[r["bits"] for r in primary if r["seed"]==s and r["cut"]==cut and r["steps"]==16 and r["offset"]==d]
                assert len(v)==2
                rows.append(dict(offset=d,bits=np.mean(v)))
        means,errors=estimates(rows,near,"bits",{})
        axes[0].errorbar(np.array(near)+off,means,yerr=errors,fmt=marker,capsize=3,label=f"Cut at {cut}")
    axes[0].set(ylabel="Old-answer loss improvement (bits / question)",title="First 16 steps, two widths",xticks=near)
    d=[0,8,24,64]
    means,errors=estimates(fresh,d,"hit",{})
    axes[1].errorbar(d,means,yerr=errors,fmt="o",color="#086d67",capsize=4,label="Measured, 8 new seeds",zorder=4)
    n,f=fresh[0]["near"],fresh[0]["far"]
    x=np.linspace(0,64,200)
    axes[1].plot(x,f+(n-f)*2**(-x/8),color="#aa4d23",label="Frozen exponential prediction")
    axes[1].set(ylabel="Extra old answers correct per 100",title="128 steps, new models and text, cut at 320",xticks=d)
    for ax in axes:
        ax.axhline(0,color="gray",linewidth=.8,linestyle=":")
        ax.set_xlabel("Start of 8-token block, positions after cut")
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(HERE/"distance-results.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
