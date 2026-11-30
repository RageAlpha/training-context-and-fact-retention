"""Counterfactual evaluations matched on step, batch, checkpoint and update norm."""
from contextlib import redirect_stdout
import copy
import os
import time

import numpy as np
import torch

from analyze import OUT, job, stats, write_csv
from experiment import trainer as single_trainer
from run_trial import old_check

@torch.no_grad()
def apply_delta(weight, baseline, direction, scale):
    weight.copy_(baseline + scale * direction)

def probe(step, model, fw, dev, learned, web, snap, restore, set_read, one_step):
    state = snap()
    weight = model.blocks[0].attn.qkv.weight
    rows = weight.view(3,weight.shape[1],weight.shape[1])
    set_read(1)
    one_step()
    open_w = rows.detach().clone()
    restore(copy.deepcopy(state))
    set_read(0)
    one_step()
    closed_w = rows.detach().clone()
    diff = open_w - closed_w
    lengths = diff.flatten(1).norm(dim=1).tolist()
    assert min(lengths)>0
    base = old_check(model,fw,dev,learned)
    records = []
    for i,part in enumerate("qkv"):
        for label,scale in (("raw",1.),("equal",min(lengths)/lengths[i]),("reverse",-min(lengths)/lengths[i])):
            apply_delta(rows[i],closed_w[i],diff[i],scale)
            actual = (rows[i]-closed_w[i]).norm().item()
            np.testing.assert_allclose(actual, abs(scale)*lengths[i],rtol=2e-5)
            tested = old_check(model,fw,dev,learned)
            base_bits = np.array(base["per_fact_bits"])
            delta_bits = base_bits - np.array(tested["per_fact_bits"])
            records.append(dict(step=step,part=part,variant=label,raw_norm=lengths[i],used_norm=actual,
                                gain_bits=delta_bits.mean(),gain_acc=100*(tested["correct"]-base["correct"])/len(base_bits)))
            with torch.no_grad(): rows[i].copy_(closed_w[i])
    restore(copy.deepcopy(state))
    return records

def run_case(width,seed):
    folder = OUT/"single-step"/f"w{width}-s{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/"effects.csv"
    if dest.exists(): return
    pool, starts, ref = job.inputs(width,seed)
    baseline = job.load(job.path(width, seed, "none"))
    job.train.DATASETS["fineweb_v1024"] = str(pool)
    os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                      M46_STARTS=str(starts),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
    observations=[]
    arr=job.heldout(pool,seed)
    launch=single_trainer(0,torch.from_numpy(arr).cuda(),observations)
    launch.__globals__["swap_probe"]=probe
    tmp=folder/"trajectory.partial"
    if tmp.exists(): tmp.rename(folder/f"interrupted-{time.time_ns()}")
    with (folder/"run.log").open("w") as f,redirect_stdout(f):
        launch(job.args(ref["config"],f"norm-w{width}-{seed}",tmp))
    result=job.load(tmp)
    assert all(result[k]==baseline[k] for k in ("config","phase2_hash","fed_sha256","val_loss"))
    assert result["probes"].keys()==baseline["probes"].keys()
    for t,p in result["probes"].items():
        expected=baseline["probes"][t]
        assert p["per_fact_ok"]==expected["per_fact_ok"]
        np.testing.assert_allclose(p["per_fact_bits"],expected["per_fact_bits"],atol=.0100001,rtol=0)
    effects=[dict(width=width,seed=seed,**row) for block in observations for row in block]
    assert len(effects)==36 and sorted({r["step"] for r in effects})==[0,32,64,96]
    for r in effects:
        if r["step"]!=0 or r["variant"]!="raw": continue
        recorded=job.load(job.path(width,seed,r["part"]))
        np.testing.assert_allclose(r["used_norm"],recorded["swap_norms"][0],rtol=2e-5)
        expected=np.mean(baseline["first_check"]["per_fact_bits"])-np.mean(recorded["first_check"]["per_fact_bits"])
        np.testing.assert_allclose(expected,r["gain_bits"],rtol=0,atol=1e-5)
    stage=dest.with_suffix(".partial")
    write_csv(stage,effects)
    stage.replace(dest)
    tmp.replace(folder/"trajectory.json")
    job.train._CK.clear()
    print(f"norm check {width=} {seed=}",flush=True)

def summarize():
    import csv
    from collections import defaultdict
    from itertools import combinations
    groups=defaultdict(lambda:defaultdict(list))
    raw=[]
    for width,seed in job.DEV+job.TEST:
        label="320 开发" if seed>=3900 else f"{width} 验证"
        with (OUT/"single-step"/f"w{width}-s{seed}"/"effects.csv").open() as f:
            data=list(csv.DictReader(f))
        raw.extend(data)
        for row in data:
            groups[label][seed,row["part"],row["variant"]].append(float(row["gain_bits"]))
    assert len(raw)==1152
    write_csv(OUT/"single-step-effects.csv",raw)
    tables=[]; pairs=[]
    for label,values in groups.items():
        seeds=sorted({s for s,_,_ in values})
        def vec(part,variant):
            assert all(len(values[s,part,variant])==4 for s in seeds)
            return np.array([np.mean(values[s,part,variant]) for s in seeds])
        for part in "qkv":
            for variant in ("raw","equal","reverse"):
                mean,lo,hi=stats(vec(part,variant),.95)
                tables.append(dict(group=label,part=part,variant=variant,mean=mean,lo=lo,hi=hi))
            mean,lo,hi=stats(vec(part,"equal")-vec(part,"reverse"),.95)
            pairs.append(dict(group=label,contrast=part+" forward-reverse",mean=mean,lo=lo,hi=hi))
        for a,b in combinations("qkv",2):
            mean,lo,hi=stats(vec(a,"equal")-vec(b,"equal"),1-.05/3)
            pairs.append(dict(group=label,contrast=a+"-"+b,mean=mean,lo=lo,hi=hi))
    write_csv(OUT/"single-step-means.csv",tables)
    write_csv(OUT/"single-step-tests.csv",pairs)

if __name__=="__main__":
    job.freeze(OUT/"NORM-PLAN.md")
    job.freeze(OUT/"norm_probe_v2.py")
    for w,s in job.DEV+job.TEST: run_case(w,s)
    summarize()
