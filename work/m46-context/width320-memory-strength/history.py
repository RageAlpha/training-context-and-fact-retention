import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"width320-article-swap"))
from paths import PAIRS,read,branch,trunk
def interval(x):
    a=np.asarray(x); m=a.mean(); half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return [float(i) for i in (m,m-half,m+half)]
def arrays(probes,ids):
    a=np.array([[p["per_fact_ok"][i]=="1" for i in ids] for p in [probes[str(s)] for s in range(0,129,8)]],dtype=float)
    return (a[0]+a[-1]+2*a[1:-1].sum(axis=0))*100/32
def prec(probe,ids):
    return np.exp2(-np.asarray(probe["per_fact_bits"])[ids])
def fit_predict(x,y,xt):
    b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    return b[0]+xt*b[1],b
def main():
    rows=[]; strata=[]
    for pair,(a,b) in enumerate(PAIRS):
        for s in (a,b):
            base=read(trunk(s))["probes"]["0"]
            ids=np.flatnonzero(np.array(list(base["per_fact_ok"]))=="1")
            confidence=prec(base,ids)
            thirds=np.array_split(np.argsort(confidence,kind="stable"),3)
            for d in (a,b):
                vals=[]
                for k in (0,256):
                    p=read(branch(s,d,k))["probes"];assert p["0"]==base
                    vals.append(arrays(p,ids))
                cut,full=vals
                rows.append([pair,s,d,confidence.mean(),cut.mean(),full.mean(),(full-cut).mean()])
                strata.append([[cut[ix].mean(),full[ix].mean(),(full[ix]-cut[ix]).mean()] for ix in thirds])
    x=np.array(rows);groups=x[:,0];gain=x[:,-1];feat=x[:,3]
    metrics={};records=[]
    for i in range(8):
        tr=groups!=i;te=~tr; xt=feat[te]
        out=[]
        for c,y in enumerate((x[:,4],x[:,5],gain)):
            mod,_=fit_predict(feat[tr],y[tr],xt)
            bas=y[tr].mean()
            orig=(76.13152,80.31214,4.18062)[c]
            e=[np.abs(y[te]-v) for v in (orig,bas,mod)]
            metrics.setdefault(("split","full","gain")[c],[]).append([v.mean() for v in e])
            out.append(mod)
        for r,yp in zip(x[te],np.array(out).T): records.append([*r,*yp])
    with (OUT/"heldout.csv").open("w") as f:
        w=csv.writer(f);w.writerow("pair model articles confidence split continuous gain pred_split pred_continuous pred_gain".split());w.writerows(records)
    report={}
    for key,es in metrics.items():
        m=np.array(es)
        report[key]={"mae_original_mean_conf":m.mean(axis=0).tolist(),"improvement_ci":interval(m[:,1]-m[:,2])}
    thirds=np.array(strata).reshape(8,4,3,3).mean(axis=1)
    report["thirds_weak_to_strong"]=thirds.mean(axis=0).tolist()
    report["gain_strong_minus_weak_ci"]=interval(thirds[:,2,2]-thirds[:,0,2])
    for key,col in (("gain",6),("split",4),("full",5)):
        _,b=fit_predict(feat,x[:,col],feat)
        report[key]["coefficients"]=b.tolist()
        report[key]["mean"]=x[:,col].mean()
    (OUT/"history.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=1))
if __name__=="__main__":main()
