"""Recreate the historical M46 grouped predictions from original raw branches."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
TOPIC = OUT.parent
sys.path.insert(0, str(TOPIC.parents[1] / "fit"))
from laws import folds_for, r2

SOURCES = [
    ("people", 192, "residual-positions/confirmation", [0, 8, 32, 128, 256]),
    ("people", 192, "town-facts/early/runs/people", [1, 4]),
    ("town", 192, "town-facts/runs", [0, 8, 128, 256]),
    ("town", 192, "town-facts/early/runs/town", [1, 4]),
    ("people", 384, "width384-first4/runs", [0, 4, 256]),
]
MODELS = ["mean", "base", "linear", "shared_saturation", "saturation"]
def arm(k):
    return {0: "split-none", 256: "continuous-none"}.get(k, f"allnear-{k}")

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def extract():
    rows = []
    start_states, articles = {}, {}
    for task, width, folder, positions in SOURCES:
        for k in positions:
            for seed in range(611, 619):
                rel = Path(folder) / arm(k) / f"{seed}.json"
                source = (TOPIC / rel).read_bytes()
                raw = json.loads(source)
                c, p = raw["config"], raw["probes"]
                assert (c["seed"], c["d_model"], c["n_layers"]) == (seed, width, 3)
                assert c["lr"] * c["glrx"] == 0.001
                assert (raw["training_span"], raw["training_rows"], raw["window"], raw["omit"]) == (512, 8, 128, "none")
                assert raw["prefix_mode"] == ("continuous" if k == 256 else "split")
                assert raw["route"] == ("plain" if k in (0, 256) else "near")
                assert k in (0, 256) or raw["boundary_k"] == k
                assert set(map(int, p)) == set(range(0, 129, 8))
                state = (c["gckpt"], p["0"], c)
                key = (task, width, seed)
                assert state == start_states.setdefault(key, state)
                feed = (raw["fed_sha256"], raw["phase2_hash"])
                assert feed == articles.setdefault(seed, feed)
                flags = [p[str(t)]["per_fact_ok"] for t in range(0, 129, 8)]
                assert all(len(s) == 320 and set(s) <= {"0", "1"} for s in flags)
                learned = [i for i, flag in enumerate(flags[0]) if flag == "1"]
                counts = [sum(s[i] == "1" for i in learned) for s in flags]
                target = 100*(counts[0] + counts[-1] + 2*sum(counts[1:-1])) / (32*len(learned))
                rows.append(dict(task=task, width=width, seed=seed, condition=arm(k), k=k,
                                 retention=target, learned=len(learned), checkpoint=str(Path(c["gckpt"]).relative_to(TOPIC)),
                                 feed_sha256=feed[0], article_sha256=feed[1], source=str(rel),
                                 source_sha256=hashlib.sha256(source).hexdigest()))
    assert len({(r["task"], r["width"], r["seed"], r["k"]) for r in rows}) == len(rows) == 128
    assert len(start_states) == len({r["checkpoint"] for r in rows}) == 24
    return rows

def design(rows, model, half, width0, town0, multi_width, multi_task):
    w = np.array([np.log2(r["width"]/width0) if multi_width else 0. for r in rows])
    t = np.array([float(r["task"] == "town") - town0 if multi_task else 0. for r in rows])
    k = np.array([r["k"] for r in rows], dtype=float)
    cols = [np.ones(len(rows))]
    if model != "mean":
        cols.extend([w, t])
    if model == "linear":
        cols.append(k / 256)
    if model in ("shared_saturation", "saturation"):
        s = k / (k + half)
        cols.append(s)
        if model == "saturation":
            cols.extend([s*w, s*t])
    return np.column_stack(cols)

def fit(rows, model):
    widths = {r["width"] for r in rows}
    tasks = {r["task"] for r in rows}
    center = (min(widths), float(all(r["task"] == "town" for r in rows)), len(widths)>1, len(tasks)>1)
    y = np.array([r["retention"] for r in rows])
    hs = (0.5, 1, 2, 4, 8, 16, 32, 64, 128) if "saturation" in model else (1,)
    best = None
    for h in hs:
        x = design(rows, model, h, *center)
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        loss = np.sum((y-x@coef)**2)
        if best is None or loss < best[0]:
            best = loss, h, coef
    return model, best[1], center, best[2]

def predict(fitted, rows):
    name, half, center, coef = fitted
    return design(rows, name, half, *center) @ coef

def evaluate(rows):
    baselines = {(r["task"],r["width"],r["seed"]):r for r in rows if r["k"] == 0}
    records = []
    for axis in ("condition", "width", "condition_and_seed"):
        for label, idx in folds_for(rows, "condition" if axis == "condition_and_seed" else axis):
            held = set(idx)
            for seed in (range(611,619) if axis == "condition_and_seed" else (None,)):
                train = [r for i,r in enumerate(rows) if i not in held and r["seed"] != seed]
                test = [rows[i] for i in idx if seed is None or rows[i]["seed"] == seed]
                splits = [baselines[r["task"],r["width"],r["seed"]] for r in test]
                for model in MODELS:
                    fitted = fit(train, model)
                    for r, base, p, b in zip(test, splits, predict(fitted, test), predict(fitted, splits)):
                        records.append(dict(model=model, axis=axis, fold=label, task=r["task"], width=r["width"],
                                            seed=r["seed"], condition=r["condition"], k=r["k"], actual=r["retention"],
                                            predicted=p, actual_gain=r["retention"]-base["retention"], predicted_gain=p-b))
    return records

def metrics(records):
    y = np.array([r["actual"] for r in records])
    p = np.array([r["predicted"] for r in records])
    gaps = [abs(r["actual_gain"]-r["predicted_gain"]) for r in records if r["k"]]
    return dict(n=len(records), r2=r2(y,p), mae=np.abs(y-p).mean(), gain_mae=np.mean(gaps))

def main():
    rows = extract()
    write_csv(OUT/"runs.csv", rows)
    results = evaluate(rows)
    write_csv(OUT/"heldout.csv", results)
    scores = []
    for model in MODELS:
        for axis in ("condition", "width", "condition_and_seed"):
            sample = [r for r in results if r["model"] == model and r["axis"] == axis]
            assert len(sample) == len(rows)
            scores.append(dict(model=model, axis=axis, **metrics(sample)))
    write_csv(OUT/"scores.csv", scores)
    cells = defaultdict(list)
    for r in results:
        if r["model"] == "saturation" and r["axis"] == "condition_and_seed":
            cells[r["width"],r["task"],r["k"]].append(r)
    cell_means = [dict(width=w,task=t,k=k,n=len(group), **{key:np.mean([r[key] for r in group])
                  for key in ("actual","predicted","actual_gain","predicted_gain")})
                  for (w,t,k),group in sorted(cells.items())]
    write_csv(OUT/"condition-means.csv", cell_means)
    lines = ["Historical grouped out-of-fold predictions (128 branches, 24 checkpoints, 8 seed IDs)",
             "MAE and gain MAE in retention percentage points. Gain MAE excludes split vs itself."]
    for model in MODELS:
        group = [r for r in scores if r["model"] == model]
        lines.append(f"{model}: Score 1 = {min(r['r2'] for r in group[:2]):.4f} (worst grouped R²)")
        for r in group:
            lines.append(f"  {r['axis']}: R² {r['r2']:.4f}, MAE {r['mae']:.3f}, gain MAE {r['gain_mae']:.3f}")
    (TOPIC/"score1.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
