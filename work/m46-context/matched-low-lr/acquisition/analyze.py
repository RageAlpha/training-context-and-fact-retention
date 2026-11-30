"""Paired 2 x 2 comparison of the acquisition window and the subsequent window."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from scipy.stats import t, sem

out = Path(__file__).resolve().parent
rows = []
seeds = range(101, 107)
for seed in seeds:
    learned = {}
    finals = {}
    groups = {}
    controls = {}
    for acquisition, folder in ((64,out/"width128"), (256,out.parent/"width128")):
        short, long = [json.loads((folder / f"seed{seed}-w{w}.jsonl").read_text()) for w in (64,256)]
        groups[acquisition] = short
        assert short["config"] == long["config"]
        assert short["probes"]["0"] == long["probes"]["0"]
        assert short["phase2_hash"] == long["phase2_hash"]
        for w, r in ((64,short),(256,long)):
            assert r["steps"] == 512 and r["tokens"] == 4096*512
            assert r.get("acquisition_window",256) == acquisition and r["window"] == w
            assert r["config"]["glrx"] == .0625 and r["config"]["seed"] == seed
            assert r["config"]["gckpt"] == str(folder / f"trunk-{seed}.pt")
        def hits(row, step):
            flags = row["probes"][step]["per_fact_ok"]
            assert len(flags) == 320 and set(flags) <= {"0","1"}
            return {i for i,value in enumerate(flags) if value == "1"}
        learned[acquisition] = hits(short,"0")
        finals[acquisition] = [hits(r,"128") for r in (short,long)]
        controls[acquisition] = hashlib.sha256((folder / f"trunk-{seed}.pt").read_bytes()).hexdigest()
    a, b = groups[64], groups[256]
    assert a["config"] == {**b["config"],"gckpt":a["config"]["gckpt"]}
    assert a["phase2_hash"] == b["phase2_hash"]
    assert controls[64] != controls[256]
    common = learned[64] & learned[256]
    assert common
    row = dict(seed=seed, common_questions=len(common), data_sha256=a["phase2_hash"])
    for acquisition in (64,256):
        short, long = finals[acquisition]
        base = learned[acquisition]
        counts = [len(x & common) for x in (short,long)]
        row.update({f"checkpoint_sha256_{acquisition}":controls[acquisition],
                    f"initially_correct_{acquisition}":len(base),
                    f"retained_{acquisition}_then_64":counts[0],
                    f"retained_{acquisition}_then_256":counts[1],
                    f"delta_common_{acquisition}":100*(counts[1]-counts[0])/len(common),
                    f"delta_own_{acquisition}":100*(len(base&long)-len(base&short))/len(base)})
    row["interaction_common"] = row["delta_common_256"] - row["delta_common_64"]
    row["interaction_own"] = row["delta_own_256"] - row["delta_own_64"]
    rows.append(row)
with (out/"endpoints.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
summary = {}
for key in ("delta_common_64","delta_common_256","interaction_common",
            "delta_own_64","delta_own_256","interaction_own"):
    values = [r[key] for r in rows]
    center = mean(values)
    half = float(t.ppf(.975, len(values)-1)*sem(values))
    summary[key] = dict(mean=center, ci95=[center-half,center+half], per_seed=values)
summary["mean_retention_on_shared_questions"] = {
    f"acquisition{a}_then_{b}":mean(100*r[f"retained_{a}_then_{b}"]/r["common_questions"] for r in rows)
    for a in (64,256) for b in (64,256)}
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
