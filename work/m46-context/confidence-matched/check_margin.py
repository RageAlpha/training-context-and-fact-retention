"""Measure the closest competing token at acquisition, independently of the later text."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer
out=Path(__file__).resolve().parent
engine=out.parent/"engine"
sys.path.insert(0,str(engine/"env"))
from model import GPT
from facts import FactWorld

@torch.inference_mode()
def score(folder,seed,questions):
    weights=torch.load(folder/f"trunk-{seed}.pt",map_location="cpu",weights_only=False)["model"]
    row=json.loads((folder/f"seed{seed}-w256.jsonl").read_text())
    ref=row["probes"]["0"]
    model=GPT(SimpleNamespace(**row["config"])).eval()
    model.load_state_dict(weights)
    margins=[]
    errors=[]
    disagreements=[]
    for start in range(0,len(questions),64):
        items=questions[start:start+64]
        T=max(len(tokens)-1 for tokens,offset in items)
        batch=torch.zeros((len(items),T),dtype=torch.long)
        for j,(tokens,offset) in enumerate(items):
            batch[j,:len(tokens)-1]=torch.tensor(tokens[:-1])
        all_logits=model(batch)
        for j,(tokens,offset) in enumerate(items):
            index=start+j
            y=torch.tensor(tokens[offset:])
            logits=all_logits[j,offset-1:len(tokens)-1].float()
            target=logits.gather(1,y[:,None]).squeeze(1)
            bits=(torch.logsumexp(logits,1)-target).sum().item()/math.log(2)
            errors.append(abs(bits-ref["per_fact_bits"][index]))
            choices=logits.clone()
            choices.scatter_(1,y[:,None],float("-inf"))
            margin=((target-choices.max(1).values)/math.log(2)).min().item()
            margins.append(margin)
            if (margin>0)!=(ref["per_fact_ok"][index]=="1"):
                disagreements.append(index)
    return margins, max(errors), disagreements, row

def run(cohort):
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(engine/"data/fineweb_v1024/tokenizer.json"))
    rows=[]
    audit=[]
    prior=out.parent/"matched-low-lr"
    folders=({64:prior/"acquisition/width128",256:prior/"width128"} if cohort=="prior" else
             {a:out/f"acq{a}/width128" for a in (64,256)})
    with (out/cohort/"eligible-questions.csv").open() as f:
        fixed={int(r["seed"]):list(map(int,r["ids"].split())) for r in csv.DictReader(f) if r["threshold_centibits"]=="15"}
    for seed,ids in fixed.items():
        world=FactWorld(tok,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
        items=[(world.sep+p+v,len(world.sep)+len(p)) for person in world.prompt for p,v in person]
        arms={}
        for a,folder in folders.items():
            margin,error,disagree,r=score(folder,seed,items)
            arms[a]=margin,r
            audit.append(dict(seed=seed,acquisition=a,max_absolute_bit_error=error,different_exact_decisions=disagree))
        selected=[i for i in ids if abs(arms[64][0][i]-arms[256][0][i])<=.25]
        row=dict(seed=seed,n_primary=len(ids),n_double_matched=len(selected),ids=selected)
        if selected:
            correct={a:sum(arms[a][1]["probes"]["128"]["per_fact_ok"][i]=="1" for i in selected) for a in (64,256)}
            row.update(short_correct=correct[64],long_correct=correct[256],delta_pp=100*(correct[64]-correct[256])/len(selected))
        rows.append(row)
    summary=dict(seeds=rows,cpu_checks=audit,
                 mean_pp=mean(r["delta_pp"] for r in rows if "delta_pp" in r) if any("delta_pp" in r for r in rows) else None)
    (out/cohort/"margin-check.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("count and delta per seed",[(r["n_double_matched"],r.get("delta_pp")) for r in rows],"mean",summary["mean_pp"])
    print("CPU max bit error",max(r["max_absolute_bit_error"] for r in audit),
          "total mismatched greedy answers",sum(len(r["different_exact_decisions"]) for r in audit))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("fresh","prior"))
    run(p.parse_args().cohort)
