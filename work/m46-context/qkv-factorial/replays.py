"""Audit every historical replay and rescore frozen predictions with historical controls."""
from collections import defaultdict
import json
import numpy as np
from analyze import OUT, job, score, write_csv, r2

def main():
    comparisons=[]; offsets={}
    for w,s in job.DEV+job.TEST:
        _,_,ref=job.inputs(w,s)
        pairs=[("none",ref)]
        older=job.TOP/f"first-layer-qkv-o/{s}/qkv.json"
        if w==320 and older.exists(): pairs.append(("qkv",job.load(older)))
        for a,before in pairs:
            after=job.load(job.path(w,s,a))
            flips=sum(sum(x!=y for x,y in zip(row["per_fact_ok"],before["probes"][t]["per_fact_ok"])) for t,row in after["probes"].items())
            diff=score(after)[0]-score(before)[0]
            web=after["val_loss"]-before["val_loss"]
            comparisons.append(dict(width=w,seed=s,arm=a,decisions_changed=flips,decisions_total=17*320,auc_change=diff,web_change=web,exact=(flips==0 and web==0)))
            if a=="none": offsets[w,s]=diff
    assert len(comparisons)==40
    write_csv(OUT/"historical-replays.csv",comparisons)
    preds={p["tag"]:p["pred"] for p in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    raw=list(map(json.loads,(OUT/"results.jsonl").read_text().splitlines()))
    table=[]
    for w in (0,256,320,384):
        rows=[r for r in raw if w==0 or r["width"]==w]
        p=np.array([preds[r["tag"]] for r in rows])
        for historical in (False,True):
            y=np.array([r["gain"]+(offsets[r["width"],r["seed"]] if historical else 0) for r in rows])
            table.append(dict(width=w,control="historical" if historical else "current",R2=r2(y,p),MAE=np.mean(abs(y-p)),n=len(rows)))
    write_csv(OUT/"historical-sensitivity.csv",table)

if __name__=="__main__": main()
