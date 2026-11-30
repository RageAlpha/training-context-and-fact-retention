import csv
import json
import time
import numpy as np
from setup import OUT,job,PILOT,TEST,WIDTHS

selected=job.load(OUT/"selection.json")
with (OUT/"calibration.csv").open() as f: calibration=list(csv.DictReader(f))
entries=[]
for s in TEST:
    for w in WIDTHS:
        for condition,dose in (("original",0),("matched",selected["doses"][str(w)])):
            baseline=np.mean([float(r["base"]) for r in calibration if int(r["width"])==w and int(r["dose"])==dose])
            entries.append(dict(seed=s,width=w,condition=condition,dose=dose,
                                width_prediction=selected["width_gain"][str(w)],
                                headroom_prediction=selected["headroom_factor"]*(100-baseline),written=time.time()))
dest=OUT/"predictions.jsonl"
if not dest.exists():
    assert not any(OUT.glob("w*-s51*/d*-*.json"))
    with dest.open("x") as f:f.writelines(json.dumps(r)+"\n" for r in entries)
job.freeze(dest)
