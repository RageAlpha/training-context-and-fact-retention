from collections import deque
import json
import numpy as np
import torch

import experiment_v2 as ex
import setup
from setup import OUT,TEST,WIDTHS,job
import paired_stream as ps
from analyze import write_csv
from analysis_results import series,show,interval

DIR=OUT/"momentum-lifetime"
ARMS=("h1","h8","natural")

def make_patch(arm):
    length={"h1":1,"h8":8,"natural":None}[arm]
    history=deque()
    @torch.no_grad()
    def patch(model,optimizer,new):
        param=model.blocks[0].attn.qkv.weight
        beta=optimizer.cfg.mom
        assert beta==.95 and optimizer.cfg.opt=="muon"
        local_m=optimizer.state[param]["m"]
        local=local_m[2]
        candidate=new["blocks.0.attn.qkv.weight"][1][2]
        # Both candidates are evaluated on the same incoming state each step.
        increment=candidate-local
        norm=increment.norm().item()
        assert norm>0
        local.copy_(candidate)
        if length is not None:
            if len(history)==length:
                expired=history.popleft()
                local.add_(expired,alpha=-(beta**length))
            history.append(increment)
        return norm
    return patch

def algebra_check():
    rng=np.random.default_rng(7302)
    closed=rng.normal(size=(130,5))
    extra=rng.normal(size=closed.shape)
    beta=.95
    for length in (1,8):
        base=np.zeros(5);m=base.copy()
        for t,(g,u) in enumerate(zip(closed,extra)):
            base=beta*base+g
            m=beta*m+g+u
            if t>=length:m-=beta**length*extra[t-length]
            direct=base+sum(beta**(t-j)*extra[j] for j in range(max(0,t-length+1),t+1))
            np.testing.assert_allclose(m,direct,atol=1e-12,rtol=0)

def result_path(w,s,d,a):return DIR/f"w{w}-s{s}-d{d}-{a}.json"

def train_all():
    DIR.mkdir(exist_ok=True);algebra_check()
    stamp=max(job.freeze(OUT/p) for p in ("LIFETIME-PLAN.md","lifetime.py"))
    stamp=max(stamp,job.freeze(ps.DIR/"weights.json"))
    doses=job.load(OUT/"selection.json")["doses"]
    ex.path=result_path;ex.paths=ps.new_paths;setup.paths=ps.new_paths;ex.splice=make_patch
    ex.instrument_margins()
    for s in TEST:
        for w in WIDTHS:
            d=doses[str(w)]
            ref=job.load(ps.new_result(w,s,d,"none"))
            for a in ARMS:
                r=ex.run(w,s,d,a)
                assert r["started"]>stamp and len(r["swap_norms"])==128
                assert r["probes"]["0"]==ref["probes"]["0"] and all(r[k]==ref[k] for k in ("config","phase2_hash","fed_sha256"))
            raw=[job.load(result_path(w,s,d,a)) for a in ARMS]
            # Identical momentum innovations before the first finite window expires.
            for j,length in ((0,1),(1,8)):
                np.testing.assert_allclose(raw[j]["swap_norms"][:length+1],raw[2]["swap_norms"][:length+1],rtol=3e-4,atol=1e-6)
        print(f"lifetime {s} verified",flush=True)

def results():
    doses=job.load(OUT/"selection.json")["doses"]
    cases=job.load(ps.DIR/"weights.json")
    rows=[]
    for case in cases:
        s=case["seed"];ix=case["ids"]
        for scheme,z in (("equal",np.ones(len(ix))),("balanced",np.array(case["weights"]))):
            z=z/z.sum()
            for w in WIDTHS:
                d=doses[str(w)]
                ref=job.load(ps.new_result(w,s,d,"none"))
                baseline=ps.baseline(ref,ix)
                for a in ARMS:
                    r=job.load(result_path(w,s,d,a))
                    rows.append(dict(seed=s,width=w,arm=a,scheme=scheme,gain=float((ps.baseline(r,ix)-baseline)@z),
                        web=r["val_loss"]-ref["val_loss"]))
    write_csv(DIR/"results.csv",rows)
    def values(scheme,w,a):return np.array([r["gain"] for r in rows if (r["scheme"],r["width"],r["arm"])==(scheme,w,a)])
    lines=["# 更新方向需要保留几步","",
        "每个分支的 V 当步权重均用隔断更新。只改变回看带来的 V 动量差可以直接留在优化器中多久。12 个种子，两个宽度，72 条新增训练。表中为相对于同起点全隔断的平均旧题收益，单位为每百题的题数。主比较（自然衰减减 1 步）采用两宽度同时校正的 97.5% 配对区间。","",
        "|题集|宽度|保留 1 步|保留 8 步|自然衰减|自然减 1 步 [97.5%]|","|---|---:|---:|---:|---:|---:|"]
    for scheme in ("equal","balanced"):
        for w in WIDTHS:
            vals=[values(scheme,w,a) for a in ARMS]
            lines.append("|"+scheme+"|"+str(w)+"|"+"|".join(f"{v.mean():+.2f}" for v in vals)+"|"+show(vals[2]-vals[0],.975)+"|")
    lines.extend(["","按相同题目权重，宽 320 减宽 384 的收益差："])
    for a in ARMS:
        lines.append(f"\n{a} 为 "+show(values("balanced",320,a)-values("balanced",384,a))+" 道。")
    diff=(values("balanced",320,"natural")-values("balanced",320,"h1"))-(values("balanced",384,"natural")-values("balanced",384,"h1"))
    lines.append("\n直接保留时间从 1 步延长到自然衰减所产生的额外宽度差（探索性差中之差）为 "+show(diff)+" 道。仅移除过期动量的直接影响，已写入权重的间接效应可继续传递。")
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

if __name__=="__main__":
    train_all()
    results()
