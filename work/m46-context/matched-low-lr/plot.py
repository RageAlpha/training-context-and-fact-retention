"""Render seed-level differences using the two completed analyses."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parent

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

ends = read(out / "endpoints.csv")
cross = read(out / "acquisition/endpoints.csv")
fig, axes = plt.subplots(1,2,figsize=(9,4.3),layout="constrained")
colors = ["#166783", "#b04e26"]
for ax, groups, labels, title in [
    (axes[0], [[float(r["delta_pp"]) for r in ends if int(r["width"])==w] for w in (128,192)],
     ["0.75M parameters","1.50M parameters"], "Both models learned facts with a long window"),
    (axes[1], [[float(r[f"delta_common_{w}"]) for r in cross] for w in (64,256)],
     ["Learned with short","Learned with long"], "Same questions, 0.75M-parameter model"),
]:
    for values in zip(*groups):
        ax.plot([0,1],values,lw=.8,color="#9eacb3",alpha=.7,zorder=1)
    for i,values in enumerate(groups):
        ax.scatter([i]*len(values),values,color=colors[i],s=32,zorder=2)
        ax.plot([i-.12,i+.12],[sum(values)/len(values)]*2,lw=3,color="#20282b",zorder=3)
    ax.axhline(0,color="#536368",ls="--",lw=.9)
    ax.set(xticks=[0,1],xticklabels=labels,xlim=(-.3,1.3))
    ax.set_title(title,fontsize=10,pad=10)
    ax.spines[["right","top"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
axes[0].set_ylabel("Long minus short after 128 updates (percentage points)")
low = min(a.get_ylim()[0] for a in axes)
high = max(a.get_ylim()[1] for a in axes)
for ax in axes:
    ax.set_ylim(low,high)
fig.suptitle("Fact retention after reading the same new text",fontsize=14)
fig.supxlabel("Lines connect the same random seed. Black bars show six-seed means.",fontsize=9)
fig.savefig(out/"paired-differences.png",dpi=180)
