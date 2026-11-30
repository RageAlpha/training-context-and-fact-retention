"""Descriptive paired curves, including the exact same previously correct facts across widths."""
import numpy as np
from analyze import OUT, job, write_csv

def trajectory(raw, ix):
    assert len(ix)>0
    return np.array([100*np.mean((np.array(list(raw["probes"][str(t)]["per_fact_ok"]))=="1")[ix])
                     for t in range(0,129,8)])

def area(values):
    return float((values[:-1]+values[1:]).mean()/2)

def main():
    rows=[]; curves=[]; common={}
    for seed in range(611,619):
        both=np.full(320,True)
        for w in (256,384):
            flags=job.load(job.path(w,seed,"none"))["probes"]["0"]["per_fact_ok"]
            both &= np.array(list(flags))=="1"
        common[seed]=np.flatnonzero(both)
    for w,s in job.DEV+job.TEST:
        group = "320 开发" if s>=3900 else f"{w} 验证"
        baseline=job.load(job.path(w,s,"none"))
        p0=baseline["probes"]["0"]
        ids=np.flatnonzero(np.array(list(p0["per_fact_ok"]))=="1")
        rank=ids[np.argsort(np.array(p0["per_fact_bits"])[ids],kind="stable")]
        # Ties in stored start bits are split by the original question index.
        groups={f"confidence-{i+1}":part for i,part in enumerate(np.array_split(rank,4))}
        if s in common: groups["same-facts-both-widths"]=common[s]
        for a in job.ARMS:
            raw=job.load(job.path(w,s,a))
            for kind,ix in groups.items():
                base_curve=trajectory(baseline,ix)
                curve=trajectory(raw,ix)
                rows.append(dict(group=group,width=w,seed=s,arm=a,subset=kind,n=len(ix),
                                 baseline_auc=area(base_curve),gain=area(curve-base_curve)))
            diff=trajectory(raw,ids)-trajectory(baseline,ids)
            for step,d in zip(range(0,129,8),diff):
                curves.append(dict(group=group,width=w,seed=s,arm=a,step=step,gain=d))
    write_csv(OUT/"fact-subgroups.csv",rows)
    write_csv(OUT/"time-curves.csv",curves)

if __name__=="__main__": main()
