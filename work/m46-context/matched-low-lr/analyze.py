"""Check controls against the original pilot, then summarize paired training runs."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from scipy.stats import sem, t

out = Path(__file__).resolve().parent
seeds = range(101, 107)
widths = (128, 192)
times = (0, 8, 32, 64, 128)
records = []
controls = []
hashes = {}
probes_at_end = {}

def load(path):
    return json.loads(path.read_text())

def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def recalled(probe):
    flags = probe["per_fact_ok"]
    assert len(flags) == 320 and set(flags) <= {"0", "1"}
    return {i for i, flag in enumerate(flags) if flag == "1"}

def high_bits(probe):
    return mean(probe["bits_by_k"][k] for k in ("64", "128"))

def estimate(values):
    center = mean(values)
    half = t.ppf(.975, len(values)-1)*sem(values)
    return dict(mean=center, ci95=[float(center-half), float(center+half)])

for width in widths:
    previous = ("followup/seed44-lr0.0625-w64.jsonl" if width == 128
                else "holdout/seed77-lr0.0625-w64.jsonl")
    ref = load(out.parent / previous)
    folder = out / f"width{width}"
    for seed in seeds:
        checkpoint = folder / f"trunk-{seed}.pt"
        ckhash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        short, long = [load(folder / f"seed{seed}-w{w}.jsonl") for w in (64,256)]
        for row, window in ((short,64), (long,256)):
            assert row["config"] == {**ref["config"], "seed":seed, "fseed":seed, "gckpt":str(checkpoint)}
            assert row["params"] == ref["params"] and row["tokens"] == 512*4096
            assert row["steps"] == 512 and row["window"] == window
            assert row["device"] == "cuda" and row["data"] == ref["data"]
            assert set(row["probes"]) == set(map(str,times))
        batch_hash = short["phase2_hash"]
        assert batch_hash == long["phase2_hash"] and len(batch_hash) == 64
        assert hashes.setdefault(seed, batch_hash) == batch_hash
        assert short["probes"]["0"] == long["probes"]["0"]
        learned = recalled(short["probes"]["0"])
        assert learned
        controls.append(dict(width=width, seed=seed, checkpoint_sha256=ckhash,
                             data_sha256=batch_hash, initially_correct=len(learned)))
        for step in times:
            s = short["probes"][str(step)]
            l = long["probes"][str(step)]
            a, b = learned & recalled(s), learned & recalled(l)
            records.append(dict(width=width, seed=seed, step=step, learned=len(learned),
                                short_correct=len(a), long_correct=len(b),
                                only_short=len(a-b), only_long=len(b-a),
                                short_pct=100*len(a)/len(learned), long_pct=100*len(b)/len(learned),
                                delta_pp=100*(len(b)-len(a))/len(learned),
                                delta_high_bits=high_bits(l)-high_bits(s)))
            if step == 128:
                probes_at_end[width,seed] = learned, a, b
assert len(set(hashes.values())) == len(seeds)
write_csv(out/"controls.csv", controls)
write_csv(out/"observations.csv", records)
ends = [row for row in records if row["step"] == 128]
write_csv(out/"endpoints.csv", ends)
summary = {}
for width in widths:
    rows = [row for row in ends if row["width"] == width]
    deltas = [row["delta_pp"] for row in rows]
    bits = [row["delta_high_bits"] for row in rows]
    summary[width] = dict(primary=estimate(deltas), wins=sum(d>0 for d in deltas),
                          ties=deltas.count(0), losses=sum(d<0 for d in deltas),
                          mean_short=mean(row["short_pct"] for row in rows),
                          mean_long=mean(row["long_pct"] for row in rows),
                          net_answers=[row["long_correct"]-row["short_correct"] for row in rows],
                          confidence_bits=estimate(bits), bits_in_favor=sum(d<0 for d in bits),
                          prediction_met=mean(deltas)>0 and sum(d>0 for d in deltas)>=4)
summary["joint_primary_prediction_met"] = all(summary[w]["prediction_met"] for w in widths)
summary["joint_secondary_prediction_met"] = all(summary[w]["confidence_bits"]["mean"]<0 for w in widths)
end_by_key = {(r["width"],r["seed"]):r["delta_pp"] for r in ends}
summary["paired_width_difference_192_minus_128"] = estimate(
    [end_by_key[192,s]-end_by_key[128,s] for s in seeds])
# Compare the widths using exactly the same initially correct questions in each seed.
shared = []
for seed in seeds:
    a, b = [probes_at_end[w,seed] for w in widths]
    common = a[0] & b[0]
    assert common
    ds = [100*(len(common & arm[2])-len(common & arm[1]))/len(common) for arm in (a,b)]
    shared.append(dict(seed=seed, shared_initial_facts=len(common), delta_pp_128=ds[0],
                       delta_pp_192=ds[1], width_interaction=ds[1]-ds[0]))
write_csv(out/"shared-questions.csv", shared)
summary["exploratory_shared_question_width_difference"] = estimate([r["width_interaction"] for r in shared])
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
