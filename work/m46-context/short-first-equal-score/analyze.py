"""Evaluate pre-specified first crossings, fixed-budget outcomes, and seed-paired effects."""
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from scipy.stats import t

out=Path(__file__).resolve().parent
rates=(.0005,.001,.002)
windows=(64,256)
times=range(0,129,2)
targets=json.loads((out/"targets.json").read_text())
def interval(values):
    n=len(values)
    if n==0: return dict(n=0,mean=None,ci=None,positive=0,negative=0,ties=0)
    m=mean(values)
    h=float(t.ppf(.975,n-1))*stdev(values)/sqrt(n) if n>1 else None
    return dict(n=n,mean=m,ci=[m-h,m+h] if h is not None else None,
                positive=sum(x>1e-9 for x in values),negative=sum(x< -1e-9 for x in values),
                ties=sum(abs(x)<=1e-9 for x in values))
def export(file,rows):
    with (out/file).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def get_cross(curve,target):
    for prev,cur in zip(curve,curve[1:]):
        if prev["web"]>target>=cur["web"]:
            frac=(prev["web"]-target)/(prev["web"]-cur["web"])
            z={k:prev[k]+frac*(cur[k]-prev[k]) for k in ("web","step","retention","audit_web")}
            assert abs(z["web"]-target)<1e-8
            z.update(actual_step=cur["step"],actual_retention=cur["retention"],
                     actual_web=cur["web"],actual_overshoot=target-cur["web"])
            return z
    return dict.fromkeys(("web","step","retention","audit_web","actual_step","actual_retention","actual_web","actual_overshoot"))
rows=[]
controls=[]
for seed in range(401,409):
    initial=None
    ref_cfg=None
    batch=None
    for rate in rates:
        for window in windows:
            row=json.loads((out/"fresh"/str(rate)/f"seed{seed}-w{window}.jsonl").read_text())
            assert (row["steps"],row["tokens"],row["params"],row["window"])==(512,512*4096,754560,window)
            assert row["config"]["glrx"]*row["config"]["lr"]==rate and row["config"]["seed"]==row["config"]["fseed"]==seed
            assert row["acquisition_window"]==64
            p=row["probes"]
            assert set(p)=={str(i) for i in times} and p["128"]["web"]==row["val_loss"]
            if initial is None:
                initial=p["0"]
                ref_cfg=row["config"]
                batch=row["phase2_hash"]
            assert initial==p["0"] and batch==row["phase2_hash"]
            assert row["config"]=={**ref_cfg,"glrx":rate/.008}
            a=initial["per_fact_ok"]
            n=a.count("1")
            assert len(a)==320 and n>0
            curve=[]
            for step in times:
                point=p[str(step)]
                hits=sum(x==y=="1" for x,y in zip(a,point["per_fact_ok"]))
                curve.append(dict(step=step,web=point["web"],audit_web=point["audit_web"],retention=100*hits/n))
            for name in ("primary","secondary","fixed128"):
                target=None
                if name=="fixed128":
                    z=dict(curve[-1],actual_step=128,actual_retention=curve[-1]["retention"],actual_web=curve[-1]["web"],actual_overshoot=None)
                else:
                    target=round(initial["web"]-targets[name],4)
                    z=get_cross(curve,target)
                rows.append(dict(comparison=name,seed=seed,rate=rate,window=window,n_learned=n,baseline=initial["web"],target=target,**z))
    controls.append(dict(seed=seed,batch_sha256=batch,checkpoint_sha256=hashlib.sha256(Path(ref_cfg["gckpt"]).read_bytes()).hexdigest(),
                         learned=n,web_baseline=initial["web"],audit_baseline=initial["audit_web"]))
assert len(set(r["batch_sha256"] for r in controls))==len(controls)
export("controls.csv",controls)
export("matches.csv",rows)
index={(r["comparison"],r["seed"],r["rate"],r["window"]):r for r in rows}
summary={}
contrasts=[]
for group in ("primary","secondary","fixed128"):
    g={"arms":{}}
    for rate in rates:
        for window in windows:
            rs=[index[group,s,rate,window] for s in range(401,409)]
            hit=[r for r in rs if r["step"] is not None]
            g["arms"][f"{rate}-{window}"]={k:interval([r[k] for r in hit]) for k in
                     ("step","retention","audit_web","web","actual_retention")}
    matched=[]
    for seed in range(401,409):
        grid={(r,w):index[group,seed,r,w] for r in rates for w in windows}
        if any(x["step"] is None for x in grid.values()): continue
        obs=dict(seed=seed,comparison=group)
        for k in ("retention","actual_retention","step","audit_web","web"):
            diffs=[grid[r,256][k]-grid[r,64][k] for r in rates]
            obs[f"{k}_long_minus_short"]=mean(diffs)
            for rate,d in zip(rates,diffs): obs[f"{k}_window_at_{rate}"]=d
            obs[f"{k}_low_minus_high"]=mean(grid[.0005,w][k]-grid[.002,w][k] for w in windows)
        obs["audit_range"]=max(r["audit_web"] for r in grid.values())-min(r["audit_web"] for r in grid.values())
        matched.append(obs)
    contrasts.extend(matched)
    g["complete_seeds"]=[r["seed"] for r in matched]
    if matched:
        g.update({k:interval([x[k] for x in matched]) for k in matched[0] if k not in ("seed","comparison")})
    summary[group]=g
export("seed-effects.csv",contrasts)
changes={}
for key in ("retention_long_minus_short","retention_low_minus_high"):
    fixed={r["seed"]:r[key] for r in contrasts if r["comparison"]=="fixed128"}
    changes[key]=interval([r[key]-fixed[r["seed"]] for r in contrasts if r["comparison"]=="primary"])
summary["matched_minus_fixed"]=changes
summary["reached_primary"]=sum(r["step"] is not None for r in rows if r["comparison"]=="primary")
g=summary["primary"].get("retention_long_minus_short")
summary["registered_direction_met"]=bool(g and g["mean"]>0 and g["positive"]>=6 and g["n"]==8)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
for name in ("primary","secondary","fixed128"):
    print(name,"complete",summary[name]["complete_seeds"])
    for k in ("retention_long_minus_short","retention_low_minus_high","actual_retention_long_minus_short","audit_web_long_minus_short","audit_web_low_minus_high"):
        print(k,summary[name].get(k))
print("matched minus fixed",changes)
