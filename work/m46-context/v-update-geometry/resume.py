import numpy as np
from pathlib import Path
import runpy
geometry = runpy.run_path(str(Path(__file__).with_name("run.py")))
for name in ("ex","setup","ps","opt","CASES","DOSES","ARMS","HERE","SOURCE","path","meta","Intervention","RULE"):
    globals()[name] = geometry[name]

def replay(s,w,arm):
    d=DOSES[str(w)]
    target=None
    if arm in ("matched","scrambled"):
        traces=[setup.job.load(meta(width,s,"control")) for width in setup.WIDTHS]
        target=np.sqrt(np.prod([[r["relative"] for r in t] for t in traces],axis=0))
    out=path(w,s,d,arm)
    if not out.exists():
        if arm=="momentum":
            ex.splice=original
            bounds=new_stamp
        else:
            h=Intervention(w,s,arm,target)
            ex.splice=lambda a:h.patch
            opt.RULES["muon"]=h.rule
            bounds=new_stamp
        try:
            r=ex.run(w,s,d,arm)
        finally:
            opt.RULES["muon"]=RULE
        assert r["started"]>bounds
        if arm!="momentum":
            assert len(h.rows)==128
            setup.dump(meta(w,s,arm),h.rows)
    r=setup.job.load(out)
    ref=setup.job.load(ps.new_result(w,s,d,"none"))
    assert all(r[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
    assert r["probes"]["0"]==ref["probes"]["0"] and len(r["swap_norms"])==128
    assert r["started"]>old_stamp
    if arm!="momentum":
        rows=setup.job.load(meta(w,s,arm))
        assert len(rows)==128 and all(x["step"]==i+1 for i,x in enumerate(rows))

if __name__=="__main__":
    old_stamp=max(setup.job.freeze(p) for p in (HERE/"PLAN.md",HERE/"run.py"))
    new_stamp=max(setup.job.freeze(p) for p in (HERE/"REPLAY.md",HERE/"resume.py"))
    ex.path=path
    original=ex.splice
    ex.instrument_margins()
    for s in CASES:
        for arm in (*ARMS,"momentum"):
            for w in setup.WIDTHS:
                replay(s,w,arm)
        print(s,"all conditions complete",flush=True)

