"""Compare identical questions on pre-specified starting-confidence subsets."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t

out = Path(__file__).resolve().parent
prior = out.parent / "matched-low-lr"
windows = (64,256)
cutoffs = (5,10,15,25,None)
times = (0,8,32,64,128)

def save_csv(path, rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def aggregate(values):
    if not values:
        return dict(n=0,mean=None,ci95=None,positive=0,zero=0,negative=0)
    n = len(values)
    m = mean(values)
    half = float(t.ppf(.975,n-1)*stdev(values)/sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,ci95=None if half is None else [m-half,m+half],
                positive=sum(x>0 for x in values),zero=values.count(0),negative=sum(x<0 for x in values))

def compare(cohort):
    folders = ({64:prior/"acquisition/width128",256:prior/"width128"} if cohort=="prior" else
               {a:out/f"acq{a}/width128" for a in windows})
    seeds = range(101,107) if cohort=="prior" else range(201,209)
    rows, matches, controls = [], [], []
    for seed in seeds:
        arms = {}
        for a, folder in folders.items():
            for w in windows:
                r = json.loads((folder/f"seed{seed}-w{w}.jsonl").read_text())
                assert r["config"]["gckpt"] == str(folder/f"trunk-{seed}.pt")
                assert r["window"] == w and r.get("acquisition_window",256)==a
                assert r["params"]==754560 and r["steps"]==512 and r["tokens"]==512*4096
                assert r["config"]["seed"]==r["config"]["fseed"]==seed
                assert r["config"]["lr"]*r["config"]["glrx"]==.0005
                assert set(r["probes"])==set(map(str,times))
                arms[a,w] = r
            assert arms[a,64]["config"]==arms[a,256]["config"]
            assert arms[a,64]["probes"]["0"]==arms[a,256]["probes"]["0"]
        assert len({r["phase2_hash"] for r in arms.values()})==1
        assert len({json.dumps({k:v for k,v in r["config"].items() if k!="gckpt"},sort_keys=True) for r in arms.values()})==1
        controls.append(dict(seed=seed,batch_hash=arms[64,64]["phase2_hash"],same_baseline_within_acquisition=True))
        baseline = {a:arms[a,64]["probes"]["0"] for a in windows}
        assert all(len(p[k])==320 for p in baseline.values() for k in ("per_fact_ok","per_fact_bits"))
        common = [i for i in range(320) if all(p["per_fact_ok"][i]=="1" for p in baseline.values())]
        signed = {i:round(100*baseline[64]["per_fact_bits"][i])-round(100*baseline[256]["per_fact_bits"][i]) for i in common}
        for c in cutoffs:
            ids = [i for i in common if c is None or abs(signed[i])<=c]
            cut = "all" if c is None else str(c)
            matches.append(dict(seed=seed,threshold_centibits=cut,n_common=len(common),n_match=len(ids),ids=" ".join(map(str,ids))))
            if not ids:
                continue
            for step in times:
                row = dict(seed=seed,threshold_centibits=cut,step=step,n=len(ids))
                accuracy = {}
                drift = {}
                base_probs = {}
                for a in windows:
                    base_bits = mean(baseline[a]["per_fact_bits"][i] for i in ids)
                    base_probs[a] = mean(2**(-baseline[a]["per_fact_bits"][i]) for i in ids)
                    for w in windows:
                        p=arms[a,w]["probes"][str(step)]
                        retained=sum(p["per_fact_ok"][i]=="1" for i in ids)
                        row[f"correct_{a}_{w}"]=retained
                        accuracy[a,w] = 100*retained/len(ids)
                        row[f"pct_{a}_{w}"] = accuracy[a,w]
                        drift[a,w] = mean(p["per_fact_bits"][i] for i in ids)-base_bits
                row["initial_probability_gap_pp"] = 100*(base_probs[64]-base_probs[256])
                for w in windows:
                    row[f"acq_short_advantage_post{w}"] = accuracy[64,w]-accuracy[256,w]
                    row[f"acq_short_minus_long_bit_drift_post{w}"] = drift[64,w]-drift[256,w]
                for a in windows:
                    row[f"long_post_advantage_acq{a}"] = accuracy[a,256]-accuracy[a,64]
                rows.append(row)
    assert len(set(r["batch_hash"] for r in controls))==len(seeds)
    dest=out/cohort
    dest.mkdir(exist_ok=True)
    save_csv(dest/"controls.csv",controls)
    save_csv(dest/"eligible-questions.csv",matches)
    save_csv(dest/"paired-results.csv",rows)
    summary={}
    for c in ("5","10","15","25","all"):
        selected=[r for r in rows if r["threshold_centibits"]==c and r["step"]==128]
        metrics=("initial_probability_gap_pp","acq_short_advantage_post256","acq_short_advantage_post64",
                 "acq_short_minus_long_bit_drift_post256","acq_short_minus_long_bit_drift_post64",
                 "long_post_advantage_acq64","long_post_advantage_acq256",
                 "pct_64_256","pct_256_256","pct_64_64","pct_256_64")
        summary[c]={k:aggregate([r[k] for r in selected]) for k in metrics}
        summary[c]["counts"]=[r["n_match"] for r in matches if r["threshold_centibits"]==c]
        summary[c]["per_seed_delta_pp"]=[r["acq_short_advantage_post256"] for r in selected]
    primary=summary["15"]["acq_short_advantage_post256"]
    if cohort=="fresh":
        summary["directional_prediction_met"]=(primary["n"]==8 and primary["mean"]>0 and primary["positive"]>=6)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(cohort,summary["15"])
    for c in ("5","10","25","all"):
        print(c,summary[c]["counts"],summary[c]["acq_short_advantage_post256"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("prior","fresh"))
    compare(parser.parse_args().cohort)
