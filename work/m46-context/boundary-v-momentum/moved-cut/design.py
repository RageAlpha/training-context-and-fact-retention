"""Freeze numeric predictions using only the previous midpoint experiment."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent
CONTROL = PREVIOUS.parent / "v-update-geometry/constant-heads"
SEEDS = range(6201, 6209)
WIDTHS = (320, 384)
OFFSETS = (0, 8, 64)

def read(path):
    return json.loads(path.read_text())

def common(seed):
    marks = [read(CONTROL / f"{seed}-{w}-none.json")["probes"]["0"]["per_fact_ok"] for w in WIDTHS]
    return np.flatnonzero(np.logical_and.reduce([np.array(list(m)) == "1" for m in marks]))

def measures(raw, ids, steps):
    points = [raw["probes"][str(i)] for i in range(0, steps + 1, 8)]
    correct = [(np.array(list(p["per_fact_ok"]))[ids] == "1").mean() * 100 for p in points]
    loss = [np.asarray(p["per_fact_bits"])[ids].mean() for p in points]
    curves = np.array([correct, loss])
    return (curves[:, 1:] + curves[:, :-1]).mean(axis=1) / 2

def output_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def freeze_predictions():
    history = {}
    for s in SEEDS:
        ids = common(s)
        for w in WIDTHS:
            control = read(CONTROL / f"{s}-{w}-none.json")
            for steps, metric in ((16, 1), (128, 0)):
                sign = -1 if metric == 1 else 1
                for arm in ("front8", "later8"):
                    raw = read(PREVIOUS / f"{s}-{w}-{arm}.json")
                    y = measures(raw, ids, steps) - measures(control, ids, steps)
                    history[s, w, steps, arm] = sign * y[metric]
    rows = []
    for s in SEEDS:
        for w in WIDTHS:
            for cut in (128, 192):
                for d in OFFSETS:
                    for steps in (16, 128):
                        if steps == 128 and (w != 320 or cut != 192 or d == 8):
                            continue
                        n, f = [np.mean([history[k, w, steps, a] for k in SEEDS if k != s])
                                for a in ("front8", "later8")]
                        rows.append(dict(seed=s, width=w, cut=cut, offset=d, steps=steps,
                            near_mean=n, far_mean=f, relative=f+(n-f)*2**(-d/8),
                            two_groups=n if d == 0 else f, absolute=f+(n-f)*2**(-abs(cut+d-256)/8),
                            constant=(n+f)/2, zero=0))
    path = HERE / "predictions.csv"
    if path.exists():
        raise FileExistsError(path)
    output_csv(path, rows)

if __name__ == "__main__":
    freeze_predictions()
