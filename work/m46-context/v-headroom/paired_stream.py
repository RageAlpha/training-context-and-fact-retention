from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from experiment_v2 import instrument_margins
import experiment_v2 as ex
from setup import OUT,OLD,TEST,WIDTHS,job,common,base_dir,dump
from analyze import stats,write_csv
from analysis_results import series,interval,show

DIR=OUT/"second-stream"
POOL=OLD/"engine/data/fineweb_v1024"
ORIG_PATH=ex.path

def new_paths(s):return POOL,DIR/f"starts-{s}.npy"

def new_result(w,s,d,a):return DIR/f"w{w}-s{s}-d{d}-{a}.json"

def make_schedules():
    DIR.mkdir(exist_ok=True)
    data=np.memmap(POOL/"train.bin",np.uint16,"r")
    bounds=np.append(np.flatnonzero(data==0),len(data))
    docs=np.flatnonzero(np.diff(bounds)>513)
    rng=np.random.default_rng(515197)
    groups=np.array_split(rng.permutation(docs),len(TEST))
    seen=set()
    for s,g in zip(TEST,groups):
        picks=rng.choice(g,1024,replace=True)
        offsets=rng.integers(bounds[picks]+1,bounds[picks+1]-512).reshape(128,8)
        assert set(picks).isdisjoint(seen);seen.update(picks)
        dest=new_paths(s)[1]
        if dest.exists():np.testing.assert_array_equal(np.load(dest),offsets)
        else:np.save(dest,offsets)

def per_fact_areas(arr):
    return ((arr[1:]+arr[:-1])/2).mean(axis=0)

def probability(raw,ix):
    return 100*2.**-np.array(raw["probes"]["0"]["per_fact_bits"])[ix]

def baseline(raw,ix):
    return per_fact_areas((series(raw,ix)>0)*100.)

def calibrate(s,doses):
    ix=common(s)
    ref=[job.load(ORIG_PATH(w,s,doses[str(w)],"none")) for w in WIDTHS]
    x=np.vstack([(probability(ref[0],ix)-probability(ref[1],ix))/4,
                 (baseline(ref[0],ix)-baseline(ref[1],ix))/3])
    n=len(ix);ones=np.ones(n)
    A=np.vstack([ones,x]);b=np.array([n,0.,0.])
    constraint=dict(type="eq",fun=lambda z:A@z-b,jac=lambda z:A)
    ans=minimize(lambda z:.5*np.sum((z-1)**2),ones,jac=lambda z:z-1,bounds=[(0,4)]*n,
                 constraints=[constraint],method="SLSQP",options=dict(ftol=1e-9,maxiter=400))
    if not ans.success:
        # Fixed finite penalty in the stated normalized units.
        def cost(z):
            err=x@z/n
            return np.mean((z-1)**2)+1e4*np.dot(err,err)
        def jac(z):return 2*(z-1)/n+2e4*x.T@(x@z/n)/n
        ans=minimize(cost,ones,jac=jac,bounds=[(0,4)]*n,
                     constraints=[dict(type="eq",fun=lambda z:z.sum()-n,jac=lambda z:ones)],
                     method="SLSQP",options=dict(ftol=1e-9,maxiter=500))
        if not ans.success:raise RuntimeError(ans.message)
    z=ans.x
    assert min(z)>=-1e-7 and max(z)<=4.0000001 and abs(z.sum()-n)<1e-5
    return dict(seed=s,ids=ix.tolist(),weights=z.tolist(),effective=n*n/(z@z),
                calibration_residuals=(x@z/n*np.array([4,3])).tolist())

def train_all():
    for name in ("PAIR-PLAN.md","paired_stream.py"):job.freeze(OUT/name)
    doses=job.load(OUT/"selection.json")["doses"]
    make_schedules()
    lock=DIR/"weights.json"
    if not lock.exists():
        assert not any(DIR.glob("w*.json"))
        dump(lock,[calibrate(s,doses) for s in TEST])
    stamp=job.freeze(lock)
    import setup
    ex.paths=new_paths;setup.paths=new_paths;ex.path=new_result
    instrument_margins()
    for s in TEST:
        for w in WIDTHS:
            for a in ("none","v"):
                r=ex.run(w,s,doses[str(w)],a)
                assert r["started"]>stamp
        print(f"second stream {s} verified",flush=True)

def results():
    doses=job.load(OUT/"selection.json")["doses"]
    cases=job.load(DIR/"weights.json")
    rows=[];model_rows=[]
    for case in cases:
        s=case["seed"];ix=np.array(case["ids"])
        for name,z in (("equal",np.ones(len(ix))),("balanced",np.array(case["weights"]))):
            z=z/z.sum()
            def agg(arr):return float(per_fact_areas(arr)@z)
            ms={};ds={};measures={}
            for w in WIDTHS:
                d=doses[str(w)]
                b=job.load(new_result(w,s,d,"none"));v=job.load(new_result(w,s,d,"v"))
                assert b["config"]==v["config"] and b["probes"]["0"]==v["probes"]["0"]
                ref=job.load(ORIG_PATH(w,s,d,"none"))
                assert b["probes"]["0"]==ref["probes"]["0"] and b["fed_sha256"]!=ref["fed_sha256"]
                if w==320:fed=b["fed_sha256"]
                assert b["fed_sha256"]==v["fed_sha256"]==fed
                ms[w]=series(b,ix);ds[w]=series(v,ix)-ms[w]
                measures[w]=dict(conf=float(probability(b,ix)@z),control=float(baseline(b,ix)@z),
                                 gain=float((baseline(v,ix)-baseline(b,ix))@z))
                model_rows.append(dict(seed=s,width=w,scheme=name,**measures[w]))
            row=dict(seed=s,scheme=name,n=len(ix),ess=case["effective"],**{k:measures[320][k]-measures[384][k] for k in measures[320]})
            for scaled in (False,True):
                factor={w:ms[w].std(axis=1,keepdims=True) if scaled else 1. for w in WIDTHS}
                m,n=(ms[w]/factor[w] for w in WIDTHS);d,e=(ds[w]/factor[w] for w in WIDTHS)
                def G(b,x):return 100*agg(((b+x)>0).astype(float)-(b>0))
                a,b,c,h=G(m,d),G(m,e),G(n,d),G(n,e)
                letter="scaled" if scaled else "raw"
                row[letter+"_baseline"]=(a+b-c-h)/2
                row[letter+"_shift"]=(a+c-b-h)/2
                np.testing.assert_allclose(row["gain"],a-h,atol=1e-8)
            rows.append(row)
    write_csv(DIR/"paired-results.csv",rows);write_csv(DIR/"model-results.csv",model_rows)
    lines=["# 换一套文章后，考同样且配平的旧题","",
        "另跑 48 条训练。每个种子的题目权重只用第一套网页的隔断结果计算并提前冻结。新网页上直接应用这些权重，同一道题在两个模型里始终得到相同权重。此验证使用与主试验相同的十二对模型。","",
        "|指标（宽 320 减 384）|普通平均|事前配平后|","|---|---:|---:|"]
    for k,title,level in (("conf","起点正确答案概率，百分点",.90),("control","隔断全程均分，道",.90),("gain","V 增益差，道",.95),("gain","V 增益差，90% 区间",.90),("raw_baseline","原始分差分解，基线部分",.95),("raw_shift","原始分差分解，V 引起的移动部分",.95),("scaled_baseline","标准化分差分解，基线部分",.95),("scaled_shift","标准化分差分解，V 引起的移动部分",.95)):
        lines.append("|"+title+"|"+"|".join(show([r[k] for r in rows if r["scheme"]==g],level) for g in ("equal","balanced"))+"|")
    bal=[r for r in rows if r["scheme"]=="balanced"]
    ess=min(r["ess"]/r["n"] for r in bal)
    passed=all(interval([r[k] for r in bal],.90)[1]>-lim and interval([r[k] for r in bal],.90)[2]<lim for k,lim in (("conf",4),("control",3))) and ess>=.5
    lines.append(f"\n最小有效题数比例为 {ess:.1%}。预设的配平与样本量门槛"+("全部通过。" if passed else "未全部通过。"))
    for w in WIDTHS:
        lines.append(f"\n宽 {w} 配平后 V 的增益为 "+show([r["gain"] for r in model_rows if r["width"]==w and r["scheme"]=="balanced"])+" 道。")
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

if __name__=="__main__":
    train_all()
    results()
