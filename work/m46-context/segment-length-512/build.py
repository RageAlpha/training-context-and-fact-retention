"""Patch a private copy of the existing post-acquisition trainer; retain all checkpoint checks."""
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
base=out.parent/"fixed-exposure-windows/engine256"
env=out/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for p in (base/"data",base/"benchmark",*(base/"env").glob("*.py"),out/"masks.py"):
    if p.name in ("model.py","train.py"): continue
    dest=(env if p.suffix==".py" else env.parent)/p.name
    if not dest.exists(): dest.symlink_to(p)
def change(s,old,new):
    if s.count(old)!=1: raise RuntimeError(old)
    return s.replace(old,new)
model=(base/"env/model.py").read_text()
model=change(model,"torch.arange(cfg.seq_len).float(), inv","torch.arange(512).float(), inv")
(env/"model.py").write_text(model)
s=(base/"env/train.py").read_text()
lo=s.index("    positions = torch.arange(cfg.seq_len, device=dev)")
hi=s.index("    observations = {}",lo)
s=s[:lo]+'''    from masks import allowed
    cut = bool(int(os.environ["M46_CUT"]))
    visibility = allowed(window,cut,dev)
    starts_by_step = np.load(os.environ["M46_STARTS"], allow_pickle=False)
    assert starts_by_step.shape == (128,8)
    assert os.path.isfile(cfg.gckpt) and cfg.seq_len==256 and cfg.batch==16
'''+s[hi:]
s=change(s,"        starts = rng.integers(0, len(train) - cfg.seq_len - 1, nb)\n        xy = np.stack([train[s:s + cfg.seq_len + 1] for s in starts]).astype(np.int64)",'''        assert step >= fw.w1
        starts = starts_by_step[step-fw.w1]
        xy = np.stack([train[s:s + 513] for s in starts]).astype(np.int64)
        assert xy.shape==(8,513) and not np.any(xy==0)''')
s=change(s,"    for step in range(s0, a.steps):","    assert s0==fw.w1==384\n    for step in range(s0, a.steps):")
s=change(s,"row.update(window=window, phase2_hash=", "row.update(training_span=512,training_rows=8,midpoint_cut=cut,window=window, phase2_hash=")
(env/"train.py").write_text(s)
train=np.memmap(base/"data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
schedule=out/"starts"
schedule.mkdir(exist_ok=True)
for seed in range(501,509):
    rng=np.random.default_rng([512,seed])
    chosen=[]
    while len(chosen)<128*8:
        for start in rng.integers(0,len(train)-512,256):
            if not np.any(train[start:start+513]==0): chosen.append(start)
    arr=np.asarray(chosen[:1024],dtype=np.int64).reshape(128,8)
    dst=schedule/f"{seed}.npy"
    if dst.exists(): assert np.array_equal(np.load(dst),arr)
    else: np.save(dst,arr)
