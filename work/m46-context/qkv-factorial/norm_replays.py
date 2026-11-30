from collections import defaultdict
import csv
import numpy as np
from analyze import OUT, job, score, stats, write_csv

def main():
    replay=[]; good=set()
    for w,s in job.DEV+job.TEST:
        base=job.load(job.path(w,s,"none"))
        raw=job.load(OUT/f"single-step/w{w}-s{s}/trajectory.json")
        assert all(raw[k]==base[k] for k in ("config","phase2_hash","fed_sha256"))
        delta=score(raw)[0]-score(base)[0]
        flips=sum(sum(a!=b for a,b in zip(v["per_fact_ok"],base["probes"][t]["per_fact_ok"])) for t,v in raw["probes"].items())
        web=raw["val_loss"]-base["val_loss"]
        if flips==0 and web==0: good.add((w,s))
        replay.append(dict(width=w,seed=s,decisions_changed=flips,auc_change=delta,web_change=web))
    write_csv(OUT/"diagnostic-replays.csv",replay)
    rows=defaultdict(lambda:defaultdict(list))
    with (OUT/"single-step-effects.csv").open() as f:
        for r in csv.DictReader(f):
            w,s=int(r["width"]),int(r["seed"])
            if s>=3900 or (w,s) not in good: continue
            rows[w][s,r["part"],r["variant"]].append(float(r["gain_bits"]))
    reports=[]
    for w,data in rows.items():
        seeds=sorted({s for s,_,_ in data})
        def series(part,var):return np.array([np.mean(data[s,part,var]) for s in seeds])
        for a,b in (("v","q"),("v","k"),("v","reverse")):
            diff=series(a,"equal")-(series(b,"equal") if b!="reverse" else series(a,"reverse"))
            m,l,h=stats(diff,.95 if b=="reverse" else 1-.05/3)
            reports.append(dict(width=w,seeds=len(seeds),contrast=a+"-"+b,mean=m,lo=l,hi=h))
    write_csv(OUT/"diagnostic-sensitivity.csv",reports)

if __name__=="__main__":main()
