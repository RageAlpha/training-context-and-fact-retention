"""Recompute primary contrasts from raw answer flags, plus the paired size interaction."""
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev
from scipy.stats import t

out=Path(__file__).resolve().parent
small=out.parent
seeds=range(501,509)
windows=(64,128,256)
acquisitions=(64,256)
times=range(0,129,8)
sizes=(754560,1500480)
contrasts=((64,128),(128,256),(64,256))

def estimate(xs):
    m=mean(xs)
    se=stdev(xs)/sqrt(len(xs))
    df=len(xs)-1
    q90=float(t.ppf(.95,df))
    q95=float(t.ppf(.975,df))
    return dict(n=len(xs),mean=m,ci90=[m-q90*se,m+q90*se],ci95=[m-q95*se,m+q95*se],
                positive=sum(x>1e-9 for x in xs),negative=sum(x< -1e-9 for x in xs),
                ties=sum(abs(x)<=1e-9 for x in xs),values=xs)

def retained_area(probes,eligible):
    counts=[sum(probes[str(i)]["per_fact_ok"][j]=="1" for j in eligible) for i in times]
    # Each interval is eight updates, so 16 equal trapezoids cover the full horizon.
    return 100*sum(a+b for a,b in zip(counts,counts[1:]))/(32*len(eligible))

def write_rows(name,rows):
    with (out/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

areas={}
control_rows=[]
for seed in seeds:
    batch_hash=None
    for acq in acquisitions:
        arms={}
        for size,folder in zip(sizes,(small,out)):
            for win in windows:
                raw=json.loads((folder/f"acq{acq}"/f"seed{seed}-w{win}.jsonl").read_text())
                assert raw["window"]==win and raw.get("acquisition_window",256)==acq and raw["params"]==size
                if batch_hash is None: batch_hash=raw["phase2_hash"]
                assert raw["phase2_hash"]==batch_hash
                arms[size,win]=raw
            assert all(arms[size,win]["probes"]["0"]==arms[size,64]["probes"]["0"] for win in windows)
        permitted={"d_model","n_heads","dense_hidden","gckpt"}
        c_old,c_new=(arms[m,64]["config"] for m in sizes)
        assert {k for k in c_old.keys()|c_new.keys() if c_old.get(k)!=c_new.get(k)}==permitted
        assert (c_new["d_model"],c_new["n_heads"],c_new["dense_hidden"])==(192,6,384)
        learned={size:{i for i,flag in enumerate(arms[size,64]["probes"]["0"]["per_fact_ok"]) if flag=="1"} for size in sizes}
        shared=learned[sizes[0]] & learned[sizes[1]]
        assert shared
        control_rows.append(dict(seed=seed,acquisition=acq,web_sha256=batch_hash,small_initial=len(learned[sizes[0]]),
                                 large_initial=len(learned[sizes[1]]),common=len(shared)))
        for size in sizes:
            for win in windows:
                for scope,ids in (("own",learned[size]),("common",shared)):
                    areas[scope,size,seed,acq,win]=retained_area(arms[size,win]["probes"],ids)
assert len({r['web_sha256'] for r in control_rows})==8
write_rows("cross-size-controls.csv",control_rows)
result={}
seed_rows=[]
for scope in ("own","common"):
    result[scope]={}
    for lo,hi in contrasts:
        bysize={}
        for size in sizes:
            vals=[mean(areas[scope,size,s,a,hi]-areas[scope,size,s,a,lo] for a in acquisitions) for s in seeds]
            bysize[size]=vals
            seed_rows.extend(dict(scope=scope,params=size,seed=s,low=lo,high=hi,delta=v) for s,v in zip(seeds,vals))
        result[scope][f"{hi}-{lo}"]={str(m):estimate(vals) for m,vals in bysize.items()}
        result[scope][f"{hi}-{lo}"]["large_minus_small"]=estimate([b-a for a,b in zip(bysize[sizes[0]],bysize[sizes[1]])])
write_rows("cross-size-effects.csv",seed_rows)
g=result["own"]
for size,folder in zip(sizes,(small,out)):
    previously=json.loads((folder/"summary.json").read_text())["combined"]["auc"]
    for lo,hi in contrasts:
        key=f"{hi}-{lo}"
        assert all(abs(a-b)<1e-9 for a,b in zip(g[key][str(size)]["values"],previously[key]["per_seed"]))
moderate=g["128-64"][str(sizes[1])]
last=g["256-128"][str(sizes[1])]
result["decisions"]=dict(short_to_medium_gain=moderate["positive"]>=6 and moderate["ci95"][0]>0,
    medium_to_long_equivalent=last["ci90"][0]>-1 and last["ci90"][1]<1)
(out/"size-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
print("cross-size audit passed; decisions",result["decisions"])
for key,d in g.items():
    v=d[str(sizes[1])]
    print(key,"large",v["mean"],v["ci90"],v["ci95"],"positive",v["positive"],"interaction",d["large_minus_small"]["ci95"])
