"""Use existing people-only exposures at width 192 to resolve the curve-shape ambiguity."""
import numpy as np
from score import AXES, OUT, inputs, old

rows = inputs()
extra = [r for r in old.extract() if r["task"]=="people" and r["width"]==192 and r["k"] in (1,8,32,128)]
assert len(extra)==32
anchors = {(r["width"],r["seed"]):r["retention"] for r in rows if r["k"]==0}
records = []
for axis in AXES:
    for label, idx in old.folds_for(rows,axis):
        test = [rows[i] for i in idx]
        excluded = test[0][axis]
        train = [r for r in rows+extra if r[axis]!=excluded]
        assert {r[axis] for r in test} == {excluded}
        assert all(r[axis]!=excluded for r in train)
        model = old.fit(train,"saturation")
        base = [dict(r,k=0,condition=old.arm(0)) for r in test]
        for r,p,b in zip(test,old.predict(model,test),old.predict(model,base)):
            records.append(dict(axis=axis,fold=label,width=r["width"],seed=r["seed"],k=r["k"],condition=r["condition"],
                                n_train=len(train),h=model[1],actual=r["retention"],predicted=p,
                                actual_gain=r["retention"]-anchors[r["width"],r["seed"]],predicted_gain=p-b))
old.write_csv(OUT/"extra-length-heldout.csv",records)
scores = []
for axis in AXES:
    sample=[r for r in records if r["axis"]==axis]
    assert len(sample)==len(rows)
    scores.append(dict(axis=axis,**old.metrics(sample)))
old.write_csv(OUT/"extra-length-scores.csv",scores)
for r in scores: print(r)
print("Score 1",min(r["r2"] for r in scores))
