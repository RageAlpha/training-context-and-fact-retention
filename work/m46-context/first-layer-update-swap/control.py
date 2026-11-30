from contextlib import redirect_stdout
import os
from experiment import TOP,OUT,train,load,trainer,args,native_reference,SEEDS

for seed in SEEDS:
    for path in (0,1):
        raw=load(OUT/str(seed)/f"path{path}.json")
        old=load(native_reference(seed,path))
        if old["probes"]==raw["probes"]:
            continue
        dest=OUT/str(seed)/f"noswap{path}.json"
        if not dest.exists():
            base=TOP/("fresh-layer-reading" if seed>=3900 else "prospective-320-first8")
            pool=base/"reading-corpus" if seed>=3900 else TOP/"residual-positions/engine/data/fineweb_v1024"
            train.DATASETS["fineweb_v1024"]=str(pool)
            os.environ.update(M46_WINDOW="128",M46_CUT="1",M46_PREFIX="split",M46_OMIT="none",
                              M46_STARTS=str(base/f"starts/{seed}.npy"),RESIDUAL_ROUTE="plain",RESIDUAL_K="8")
            tmp=dest.with_suffix(".partial")
            with dest.with_suffix(".log").open("w") as log,redirect_stdout(log):
                trainer(path,None,[],enabled=False)(args(raw["config"],f"noswap-{seed}-{path}",tmp))
            tmp.replace(dest)
        check=load(dest)
        assert check["probes"]==raw["probes"] and check["val_loss"]==raw["val_loss"] and check["fed_sha256"]==raw["fed_sha256"]
        print(f"exact replay without intervention {seed}:{path}",flush=True)
    train._CK.clear()
