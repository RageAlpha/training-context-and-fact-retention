"""Score the balanced people-only design using the earlier formula and repository folds."""
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
TOPIC = OUT.parents[1]
sys.path.insert(0, str(TOPIC/"boundary-law"))
import evaluate as old
from laws import holdout

AXES = ("width", "condition")
WIDTHS = (192,256,320,384)
POSITIONS = {old.arm(k):k for k in (0,4,256)}
GRID = (.5,1,2,4,8,16,32,64,128)

def inputs():
    with (OUT.parent/"branches.csv").open() as f:
        rows = [dict(width=int(r["width"]),seed=int(r["seed"]),condition=r["arm"],
                     k=POSITIONS[r["arm"]],task="people",retention=float(r["auc"]))
                for r in csv.DictReader(f) if r["scope"]=="own"]
    assert len(rows)==96
    assert {(r["width"],r["condition"],r["seed"]) for r in rows} == set(product(WIDTHS,POSITIONS,range(611,619)))
    return rows

def fixed(train, h):
    center = (min(r["width"] for r in train),0.,True,False)
    x = old.design(train,"saturation",h,*center)
    coef = np.linalg.lstsq(x,[r["retention"] for r in train],rcond=None)[0]
    return "saturation",h,center,coef

def analyze(rows):
    predictions = []
    cells = []
    for axis in AXES:
        for label,indices in old.folds_for(rows,axis):
            held = set(indices)
            test = [rows[i] for i in indices]
            train = [r for i,r in enumerate(rows) if i not in held]
            assert {r[axis] for r in train}.isdisjoint(r[axis] for r in test)
            fitted = {name:old.fit(train,name) for name in old.MODELS}
            fitted["fixed_h4"] = fixed(train,4)
            split_rows = [dict(r,condition=old.arm(0),k=0) for r in test]
            observed_split = {(r["width"],r["seed"]):r["retention"] for r in rows if not r["k"]}
            for name,model in fitted.items():
                for r,p,b in zip(test,old.predict(model,test),old.predict(model,split_rows)):
                    actual = r["retention"]
                    predictions.append(dict(model=name,axis=axis,fold=label,width=r["width"],seed=r["seed"],
                                            condition=r["condition"],k=r["k"],actual=actual,predicted=p,
                                            actual_gain=actual-observed_split[r["width"],r["seed"]], predicted_gain=p-b))
            fits = [fixed(train,h) for h in GRID]
            y = np.array([r["retention"] for r in train])
            losses = [sum((y-old.predict(m,train))**2) for m in fits]
            tied = [m for m,s in zip(fits,losses) if s-min(losses)<1e-7]
            if axis=="condition":
                assert len(tied)==len(GRID)
            for w,k in sorted({(r["width"],r["k"]) for r in test}):
                sample = [r for r in predictions if r["axis"]==axis and r["fold"]==label and r["model"]=="saturation" and r["width"]==w and r["k"]==k]
                assert len(sample)==8
                point = [r for r in test if r["width"]==w and r["k"]==k][:1]
                alternatives = [old.predict(m,point)[0] for m in tied]
                cells.append(dict(axis=axis,fold=label,width=w,k=k,h_selected=fitted["saturation"][1],n_tied=len(tied),
                                  possible_low=min(alternatives),possible_high=max(alternatives),
                                  **{key:np.mean([r[key] for r in sample]) for key in
                                     ("actual","predicted","actual_gain","predicted_gain")}))
    return predictions,cells

def main():
    rows = inputs()
    preds,cells = analyze(rows)
    old.write_csv(OUT/"heldout.csv",preds)
    old.write_csv(OUT/"cells.csv",cells)
    scores=[]
    lines=[]
    for model in [*old.MODELS,"fixed_h4"]:
        groups = [old.metrics([r for r in preds if r["axis"]==axis and r["model"]==model]) for axis in AXES]
        verified = holdout(lambda train,_:fixed(train,4) if model=="fixed_h4" else old.fit(train,model),
                           lambda trained,test,_:old.predict(trained,test), rows,
                           np.array([r["retention"] for r in rows]),AXES)
        score=min(g["r2"] for g in groups)
        lines.append(f"{model}  Score 1 = {score:.5f}")
        for axis,g in zip(AXES,groups):
            assert g["n"]==96 and abs(verified[axis][0]-g["r2"])<1e-9
            scores.append(dict(model=model,axis=axis,score1=score,**g))
            lines.append(f"  {axis}  R² {g['r2']:.5f}  MAE {g['mae']:.4f}  gain MAE {g['gain_mae']:.4f}")
    old.write_csv(OUT/"metrics.csv",scores)
    (OUT/"score1.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    for c in cells:
        if c["width"]==320: print(c)
if __name__=="__main__":
    main()
