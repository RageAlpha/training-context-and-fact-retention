"""Resample validation seeds, preserving pairing across arms and across widths 256/384."""
from collections import defaultdict
import json
import numpy as np
from analyze import OUT, write_csv

def main():
    pred={r["tag"]:r for r in map(json.loads,(OUT/"predictions.jsonl").read_text().splitlines())}
    rows=list(map(json.loads,(OUT/"results.jsonl").read_text().splitlines()))
    by=defaultdict(list)
    for r in rows:
        y=r["gain"];p=pred[r["tag"]]["models"]
        by[r["seed"]].append([1,y,y*y,(y-p["add"])**2,abs(y-p["add"]),abs(y-p["count"])])
    assert len(by)==16
    rng=np.random.default_rng(46129)
    def bootstrap(seeds):
        mass=np.stack([np.sum(by[s],axis=0) for s in seeds])
        index=rng.integers(0,len(seeds),size=(20000,len(seeds)))
        return mass[index].sum(axis=1)
    sample=bootstrap(range(611,619))+bootstrap(range(1901,1909))
    original=np.sum([np.sum(v,axis=0) for v in by.values()],axis=0)[None,:]
    def metrics(s):
        n,sy,sy2,sq,ab,ac=s.T
        return [1-sq/(sy2-sy**2/n),ab/n,(ac-ab)/n]
    table=[]
    for key,z,point in zip(("R2","MAE","count_MAE_minus_add_MAE"),metrics(sample),metrics(original)):
        lo,hi=np.quantile(z,[.025,.975])
        table.append(dict(metric=key,estimate=point[0],lo95=lo,hi95=hi,bootstrap_samples=20000))
    write_csv(OUT/"seed-bootstrap.csv",table)

if __name__=="__main__":main()
