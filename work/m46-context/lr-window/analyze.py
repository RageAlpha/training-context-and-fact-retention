"""Audit paired arms and compute seed-level summaries for the learning-rate experiment."""
import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from scipy.stats import t

root=Path(__file__).resolve().parent
windows=(64,256)
times=(0,8,32,64,128)

def interval(xs):
    m=mean(xs)
    h=float(t.ppf(.975,len(xs)-1))*stdev(xs)/sqrt(len(xs))
    return dict(mean=m,ci=[m-h,m+h],wins=sum(x>1e-9 for x in xs),ties=sum(abs(x)<=1e-9 for x in xs),
                losses=sum(x< -1e-9 for x in xs),values=xs)

def write_rows(path,rows):
    with path.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def analyze(holdout):
    data=root/"replication" if holdout else root
    prior=root.parent/"confidence-matched"
    seeds=range(301,307) if holdout else range(201,209)
    rates=(.0005,.002) if holdout else (.0005,.001,.002)
    matched={}
    if not holdout:
        with (prior/"fresh/eligible-questions.csv").open() as f:
            matched={int(r["seed"]):list(map(int,r["ids"].split())) for r in csv.DictReader(f) if r["threshold_centibits"]=="15"}
    rows,checks=[],[]
    for seed in seeds:
        arms={}
        for a in windows:
            for w in windows:
                for rate in rates:
                    folder=prior/f"acq{a}"/"width128" if not holdout and rate==.0005 else data/f"acq{a}"/str(rate)
                    r=json.loads((folder/f"seed{seed}-w{w}.jsonl").read_text())
                    assert (r["steps"],r["tokens"],r["params"])==(512,512*4096,754560)
                    assert (r.get("acquisition_window",256),r["window"])==(a,w)
                    cfg=r["config"]
                    assert cfg["lr"]*cfg["glrx"]==rate and cfg["seed"]==cfg["fseed"]==seed
                    assert set(r["probes"])==set(map(str,times))
                    arms[a,w,rate]=r
            ref=arms[a,64,.0005]
            for w in windows:
                for rate in rates:
                    r=arms[a,w,rate]
                    assert r["config"]=={**ref["config"],"glrx":rate/.008}
                    assert r["probes"]["0"]==ref["probes"]["0"]
        assert len({r["phase2_hash"] for r in arms.values()})==1
        initial={a:arms[a,64,.0005]["probes"]["0"] for a in windows}
        ids={a:[i for i,v in enumerate(p["per_fact_ok"]) if v=="1"] for a,p in initial.items()}
        common=sorted(set(ids[64]) & set(ids[256]))
        close=[i for i in common if abs(round(initial[64]["per_fact_bits"][i]*100)-round(initial[256]["per_fact_bits"][i]*100))<=15]
        if not holdout: assert close==matched[seed]
        assert close and all(len(p["per_fact_ok"])==320 for p in initial.values())
        checks.append(dict(seed=seed,phase2_sha256=ref["phase2_hash"],short_initial=len(ids[64]),long_initial=len(ids[256]),common=len(common),matched=len(close)))
        for rate in rates:
            for step in times:
                row=dict(seed=seed,rate=rate,step=step)
                for a in windows:
                    for w in windows:
                        r=arms[a,w,rate]
                        p=r["probes"][str(step)]
                        for name,qs in (("own",ids[a]),("common",common),("matched",close)):
                            row[f"{name}_{a}_{w}"]=100*sum(p["per_fact_ok"][i]=="1" for i in qs)/len(qs)
                        row[f"bits_{a}_{w}"]=mean(p["per_fact_bits"][i]-initial[a]["per_fact_bits"][i] for i in common)
                        row[f"final_val_{a}_{w}"]=r["val_loss"]
                for w in windows:
                    row[f"retention_{w}"]=mean(row[f"own_{a}_{w}"] for a in windows)
                row["retention_both"]=mean(row[f"retention_{w}"] for w in windows)
                row["window_gain"]=row["retention_256"]-row["retention_64"]
                for name in ("matched","common"):
                    row[f"short_acq_{name}"]=row[f"{name}_64_256"]-row[f"{name}_256_256"]
                row["bits_window_diff"]=mean(row[f"bits_{a}_256"]-row[f"bits_{a}_64"] for a in windows)
                row["val_window_diff"]=mean(row[f"final_val_{a}_256"]-row[f"final_val_{a}_64"] for a in windows)
                rows.append(row)
    assert len({r["phase2_sha256"] for r in checks})==len(seeds)
    write_rows(data/"paired.csv",rows)
    write_rows(data/"controls.csv",checks)
    metrics=("retention_64","retention_256","window_gain","retention_both","short_acq_matched","short_acq_common","bits_window_diff","val_window_diff","matched_64_256","matched_256_256")
    def vals(rate,step,key):
        return [r[key] for r in rows if r["rate"]==rate and r["step"]==step]
    summary={str(rate):{str(step):{k:interval(vals(rate,step,k)) for k in metrics} for step in times} for rate in rates}
    def diff(x,y):
        return interval([a-b for a,b in zip(x,y)])
    changes={}
    for key in ("window_gain","retention_both","short_acq_matched","short_acq_common"):
        changes[key]=diff(vals(.002,128,key),vals(.0005,128,key))
    changes["early_minus_final_at_high"]=diff(vals(.002,32,"window_gain"),vals(.002,128,"window_gain"))
    summary["changes"]=changes
    (data/"summary.json").write_text(json.dumps(summary,indent=2))
    for rate in rates:
        print(rate,[(s,round(summary[str(rate)][str(s)]["retention_both"]["mean"],2),round(summary[str(rate)][str(s)]["window_gain"]["mean"],2)) for s in times])
        print("short-acquisition advantage, matched and common",*[round(summary[str(rate)]["128"][k]["mean"],2) for k in ("short_acq_matched","short_acq_common")])
    print("changes",json.dumps(changes))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--holdout",action="store_true")
    analyze(p.parse_args().holdout)
