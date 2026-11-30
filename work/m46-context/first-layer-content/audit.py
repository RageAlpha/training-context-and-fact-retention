"""Independent reconstruction of the inputs, source-document swaps and historical control scores."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
TOP=OUT.parent

def read(p):
    return json.loads(p.read_text())

def retention(r):
    p=r["probes"]; ix=[i for i,x in enumerate(p["0"]["per_fact_ok"]) if x=="1"]
    n=[sum(p[str(k)]["per_fact_ok"][i]=="1" for i in ix) for k in range(0,129,8)]
    return (n[0]+2*sum(n[1:-1])+n[-1])*100/(32*len(ix))

def main():
    rows=[];mass=[]
    frozen={parts[2]:parts[1] for line in (TOP/"FREEZE.md").read_text().splitlines() if len(parts:=line.split())==3}
    for name in ("PLAN.md","DECOMPOSITION.md","PLACEBO.md","placebo-tokens.npy","frequencies.npy"):
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==frozen[str((OUT/name).relative_to(TOP))]
    for first in (3901,1901):
        fresh=first==3901
        base=TOP/("fresh-layer-reading" if fresh else "prospective-320-first8")
        pool=base/"reading-corpus" if fresh else TOP/"residual-positions/engine/data/fineweb_v1024"
        flat=np.memmap(pool/"train.bin",np.uint16,"r");ends=np.flatnonzero(flat==0)
        for seed in range(first,first+8):
            starts=np.load(base/f"starts/{seed}.npy")
            doc=np.searchsorted(ends,starts)
            np.testing.assert_array_equal(doc,np.searchsorted(ends,starts+512))
            stream=hashlib.sha256();fed=hashlib.sha256()
            for a in starts:
                xy=flat[a[:,None]+np.arange(513)].astype(np.int64)
                assert 0 not in xy
                stream.update(xy.tobytes());fed.update(xy[:,:-1].tobytes());fed.update(xy[:,1:].tobytes())
            trunk=read(base/f"trunks/{seed}.json")
            for p in sorted((OUT/str(seed)).glob("*.json")):
                r=read(p)
                for docs,shift in zip(doc,r["shifts"],strict=True):
                    assert 1<=shift<=7 and (docs!=np.roll(docs,shift)).all()
                assert (r["fed_sha256"],r["phase2_hash"])==(fed.hexdigest(),stream.hexdigest())
                assert r["config"]==trunk["config"] and r["probes"]["0"]==trunk["probes"]["0"]
                assert r["calls"]==[128]*3 and 0<r["started"]<r["finished"]
                diff=None
                if p.stem in ("split","self"):
                    if fresh:
                        ref=base/str(seed)/("read1.json" if p.stem=="self" else "read0.json")
                    elif p.stem=="self":
                        ref=TOP/f"width320-memory-strength/upper-layer-mechanism/{seed}/read1.json"
                    else:
                        ref=base/f"runs/m46-prospective-w320-s{seed}-k0.json"
                    diff=retention(r)-retention(read(ref))
                rows.append(dict(seed=seed,mode=p.stem,control_difference=diff))
                if p.stem in ("keys","restore"):
                    for measure in r["mass_diagnostics"]:
                        mass.append(dict(seed=seed,mode=p.stem,**measure))
    for fname,records in (("audit.csv",rows),("attention-mass.csv",mass)):
        if not records:continue
        with (OUT/fname).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    ds=[abs(r["control_difference"]) for r in rows if r["control_difference"] is not None]
    print("audited",len(rows),"branches;",len(ds),"historical control comparisons; maximum score difference",max(ds))
    for first in (3901,1901):
        m=[r for r in mass if first<=r["seed"]<first+8 and r["step"]==0 and r["mode"]=="keys"]
        if m:print(first,"initial local attention (first,first8,next24)",[round(np.mean([r[k] for r in m]),4) for k in ("first","first8","next24")])
if __name__=="__main__":main()
