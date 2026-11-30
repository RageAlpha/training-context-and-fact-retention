"""Audit fresh document streams and compare the registered loss interventions."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import BASE, REFERENCE, SEEDS, fmt, interval, scores

ARMS=("split-none","continuous-none","foreign-none","foreign_early-none","split-boundary","continuous-boundary","split-placebo","continuous-placebo")
LABEL=("隔断／全部目标","真实／全部目标","其他文档／全部目标","仅前8个位置可看其他文档／全部目标",
       "隔断／略过边界8个目标","真实／略过边界8个目标","隔断／略过对照8个目标","真实／略过对照8个目标")
def contrast(values,left,right):
    return [a-b for a,b in zip(values[left],values[right])]

def main():
    corpus=np.memmap(BASE/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
    ends=np.flatnonzero(corpus==0)
    old_docs=set(np.searchsorted(ends,np.concatenate([np.load(BASE/f"starts/{s}.npy").ravel() for s in SEEDS])))
    new_docs=set()
    vals={k:[] for k in ARMS}
    exact_final={k:[] for k in ARMS}
    arms=[]
    for s in SEEDS:
        starts=np.load(HERE/f"starts/{s}.npy")
        rows={k:json.loads((HERE/"runs"/k/f"{s}.json").read_text()) for k in ARMS}
        ref=json.loads((REFERENCE/f"acq256/split/seed{s}-w128.jsonl").read_text())
        digests={k:hashlib.sha256() for k in ("canonical","orig","foreign")}
        shifts=rows["foreign-none"]["shifts"]
        assert shifts==rows["foreign_early-none"]["shifts"] and len(shifts)==128
        for offsets,shift in zip(starts,shifts):
            batch=corpus[offsets[:,None]+np.arange(513)].astype(np.int64)
            assert not (batch==0).any()
            docs=np.searchsorted(ends,offsets)
            assert np.array_equal(docs,np.searchsorted(ends,offsets+512))
            new_docs.update(docs.tolist())
            index=(np.arange(8)-shift)%8
            assert np.all(docs!=docs[index])
            digests["canonical"].update(batch.tobytes())
            for offset in (0,1):
                tokens=batch[:,offset:offset+512]
                digests["orig"].update(tokens.tobytes())
                swapped=tokens.copy()
                swapped[:,:256]=tokens[index,:256]
                digests["foreign"].update(swapped.tobytes())
        for k,r in rows.items():
            mode,omit=k.split("-")
            assert r["fed_sha256"]==digests["foreign" if "foreign" in mode else "orig"].hexdigest()
            assert r["phase2_hash"]==digests["canonical"].hexdigest()
            assert r["probes"]["0"]==ref["probes"]["0"] and r["config"]==ref["config"]
            assert (r["prefix_mode"],r["omit"],r["midpoint_cut"],r["window"])==(mode,omit,mode=="split",128)
            auc,final,learned=scores(r)
            vals[k].append(auc)
            exact_final[k].append(final)
            arms.append(dict(seed=s,mode=mode,omit=omit,learned=learned,auc=auc,final=final,web=r["val_loss"]))
    assert not (new_docs & old_docs)
    with (HERE/"arms.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=arms[0]);w.writeheader();w.writerows(arms)
    lines=[f"独立抽取后续新文档，使用 {len(new_docs)} 个不同源文档，与第一阶段后续训练的 {len(old_docs)} 个源文档零交集。模型起点沿用先前的 8 个种子（只用获取窗口 256）。",
           "仅移除指定位置的下一词预测损失，文字仍作为模型输入。位置 256–263 为后半段最前 8 个查询位置，位置 192–199 为等量安慰对照。以下均为百分比。","",
           "条件／全程平均保留率／终点保留率"]
    for k,label in zip(ARMS,LABEL):
        lines.append(f"{label}　{mean(vals[k]):.2f}　{mean(exact_final[k]):.2f}")
    pairs={}
    for omit in ("none","boundary","placebo"):
        pairs["continuous_minus_split_"+omit]=contrast(vals,"continuous-"+omit,"split-"+omit)
    pairs["foreign_minus_split"]=contrast(vals,"foreign-none","split-none")
    pairs["continuous_minus_foreign"]=contrast(vals,"continuous-none","foreign-none")
    pairs["foreign_early_minus_split"]=contrast(vals,"foreign_early-none","split-none")
    pairs["omit_boundary_minus_placebo_gap"]=contrast(pairs,"continuous_minus_split_boundary","continuous_minus_split_placebo")
    pairs["omit_boundary_minus_all_gap"]=contrast(pairs,"continuous_minus_split_boundary","continuous_minus_split_none")
    pairs["benefit_omit_boundary_in_split"]=contrast(vals,"split-boundary","split-placebo")
    pairs["benefit_omit_boundary_in_continuous"]=contrast(vals,"continuous-boundary","continuous-placebo")
    lines+=["","全程平均配对差及 95% t 区间（百分点）"]
    for name,v in pairs.items():
        lines.append(f"{name}　{fmt(v)}　正向 {sum(x>0 for x in v)}/8")
    lines.append("真实前文减他篇前文的 90% 区间　"+fmt(pairs["continuous_minus_foreign"],.90))
    lines+=["","以种子为单位；区间未进行多项比较校正。应用于新文档的模型沿用，不能算独立模型复验。"]
    (HERE/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    with (HERE/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["contrast","seed","difference"])
        for name,v in pairs.items():
            w.writerows(zip([name]*len(v),SEEDS,v))
    print("\n".join(lines))

if __name__=="__main__": main()
