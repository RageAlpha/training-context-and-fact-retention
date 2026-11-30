from contextlib import redirect_stdout
from pathlib import Path
import os
import runpy
import subprocess
import sys
import time
import numpy as np
from analyze_geometry import accuracy, interval, csv_out, read

geo=runpy.run_path(str(Path(__file__).with_name("run.py")))
HERE=geo["HERE"]
ex,setup,ps=geo["ex"],geo["setup"],geo["ps"]
DIR=HERE/"constant-heads"
DIR.mkdir(exist_ok=True)
SEEDS=range(6201,6209)

def stream(s):
    return ps.POOL,ps.DIR/f"starts-{s-1100}.npy"

def out(w,s,d,a):
    return DIR/f"{s}-{w}-{a}.json"

def trunk(w,s):
    ck=DIR/f"{s}-{w}.pt"
    dest=DIR/f"{s}-{w}-acquire.json"
    if not dest.exists():
        base=read(setup.OUT/f"w{w}-s5101/trunk.json")
        cfg=dict(base["config"],seed=s,fseed=s,gckpt=str(ck),n_heads=8,dense_hidden=640)
        assert cfg["n_layers"]==3 and cfg["d_model"]==w
        tmp=dest.with_suffix(".partial")
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable,"-I",str(setup.ACQUIRE),*setup.job.args(cfg,f"constant-heads-{s}-{w}",tmp)],
                check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,M46_WINDOW="128"))
        assert read(tmp)["config"]==cfg and ck.exists()
        tmp.replace(dest)
    return read(dest)

def summary():
    rows=[]
    for s in SEEDS:
        raw={(w,a):read(out(w,s,0,a)) for w in setup.WIDTHS for a in ("none","momentum")}
        flags=[np.array(list(raw[w,"none"]["probes"]["0"]["per_fact_ok"]))=="1" for w in setup.WIDTHS]
        ids=np.flatnonzero(flags[0]&flags[1]);assert len(ids)>0
        z=np.ones(len(ids))/len(ids)
        metrics={}
        assert len({(r["phase2_hash"],r["fed_sha256"]) for r in raw.values()})==1
        for w in setup.WIDTHS:
            co,mo=raw[w,"none"],raw[w,"momentum"]
            assert co["probes"]["0"]==mo["probes"]["0"] and co["config"]==mo["config"]
            assert (co["config"]["n_heads"],co["config"]["dense_hidden"])==(8,640)
            b=accuracy(co,ids,z);m=accuracy(mo,ids,z)
            p=100*2**(-np.array(co["probes"]["0"]["per_fact_bits"])[ids])
            metrics.update({f"base{w}":b,f"gain{w}":m-b,f"prob{w}":p.mean()})
        rows.append(dict(seed=s,questions=len(ids),**metrics,gap=metrics["gain320"]-metrics["gain384"]))
    csv_out("constant-heads.csv",rows)
    def val(key):return np.array([r[key] for r in rows])
    lines=["# 固定头数、前馈宽度和复习次数后再比较","",
        "独立的 8 对全新三层模型，全部固定 8 个注意力头、640 维前馈层、零次额外复习。从 16 个新训练的知识检查点运行 32 条继续训练。旧人物题和模型初始随机种子为全新，沿用第三套网页前八组顺序。表内为跨种子的均值及 95% 区间。","","|指标|宽 320|宽 384|","|---|---:|---:|"]
    for key,name in (("base","隔断全程均分，每百题"),("prob","阅读前正确答案平均概率，%"),("gain","V 动量的全程收益，每百题")):
        lines.append(f"|{name}|{interval(val(key+'320'))}|{interval(val(key+'384'))}|")
    lines+=["",f"事先预测的两宽度收益差为 {interval(val('gap'))} 道，{(val('gap')>0).sum()}/8 对方向为正。两模型在开始读文章前均答对的题数为 {val('questions').min()}–{val('questions').max()} 道。","",
        "固定头数之后，每头维度仍随总宽度从 40 变为 48，总参数量也随之变化。这轮比较还保留了由模型自己学出的旧知识强度差异。"]
    (HERE/"ARCHITECTURE.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

if __name__=="__main__":
    stamp=max(setup.job.freeze(p) for p in (HERE/"ARCH-PLAN.md",HERE/"arch.py"))
    # Queue on the same A5000 after the primary jobs rather than sharing the GPU.
    while not (HERE/"5112-384-momentum.json").exists():
        time.sleep(4)
    setup.paths=ex.paths=stream
    ex.trunk=trunk
    ex.path=out
    ex.instrument_margins()
    for s in SEEDS:
        for w in setup.WIDTHS:
            for a in ("none","momentum"):
                raw=ex.run(w,s,0,a)
                assert raw["started"]>stamp
        print(s,"verified",flush=True)
    summary()
