from contextlib import redirect_stdout
import sys,json,os,time
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
prior=root.parent/"residual-positions"
task=sys.argv[1]
assert task in ("people","town")
sys.path.insert(0,str(here/task/"env"))
import train
keys="vocab d_model n_layers n_heads dense_hidden seed fseed seq_len batch lr mlr glrx opt sched warmup facts fkmax fwlo fwhi freq_eval clip mwd gckpt".split()
for seed in range(611,619):
    path=(root if task=="town" else prior)/f"trunks/{seed}.json"
    while not path.exists():time.sleep(5)
    trunk=json.loads(path.read_text())
    cfg=trunk["config"]
    previous=json.loads((prior/f"confirmation/split-none/{seed}.json").read_text())
    for width in (1,4):
        d=here/"runs"/task/f"allnear-{width}"
        d.mkdir(parents=True,exist_ok=True)
        dst=d/f"{seed}.json"
        if dst.exists():continue
        tmp=dst.with_suffix(".partial")
        assert not tmp.exists()
        os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",M46_STARTS=str(prior/f"starts/{seed}.npy"),RESIDUAL_ROUTE="near",RESIDUAL_K=str(width))
        args=["--method","dense","--device","cuda","--data","fineweb_v1024","--steps","512","--threads","2","--eval_seqs","64","--tag",f"{task}-{width}-{seed}","--out",str(tmp),"--set",*(f"{k}={cfg[k]}" for k in keys)]
        with dst.with_suffix(".log").open("w") as f,redirect_stdout(f):train.main(args)
        row=json.loads(tmp.read_text())
        assert (row["config"],row["probes"]["0"],row["route"],row["boundary_k"])==(cfg,trunk["probes"]["0"],"near",width)
        assert row["fed_sha256"]==previous["fed_sha256"] and set(row["facts_eval"]["acc_by_attr"])==set(trunk["facts_eval"]["acc_by_attr"])
        tmp.replace(dst)
    train._CK.clear()
    print(task,seed,flush=True)
