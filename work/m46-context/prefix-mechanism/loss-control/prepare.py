from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
p=here.parent
base=p.parent/"segment-length-512"
corpus=np.memmap(base/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
ends=np.flatnonzero(corpus==0)
old=np.concatenate([np.load(base/f"starts/{s}.npy").ravel() for s in range(501,509)])
excluded=np.zeros(len(ends)+1,dtype=bool)
excluded[np.searchsorted(ends,old)]=True
(here/"starts").mkdir(exist_ok=True)
for s in range(501,509):
    rng=np.random.default_rng([20261128,910,s])
    selected=[]
    while len(selected)<1024:
        cand=rng.integers(0,len(corpus)-513,4096)
        doc=np.searchsorted(ends,cand)
        keep=~excluded[doc] & (doc==np.searchsorted(ends,cand+512)) & (corpus[cand]!=0) & (corpus[cand+512]!=0)
        selected.extend(cand[keep])
    starts=np.array(selected[:1024]).reshape(128,8)
    path=here/f"starts/{s}.npy"
    if path.exists(): assert np.array_equal(np.load(path),starts)
    else: np.save(path,starts)
engine=here/"engine"
env=engine/"env"
env.mkdir(parents=True,exist_ok=True)
for item in [p/"engine/data",p/"engine/benchmark",*(p/"engine/env").glob("*.py")]:
    if item.name=="train.py": continue
    dest=(env if item.suffix==".py" else engine)/item.name
    if not dest.exists(): dest.symlink_to(item)
src=(p/"engine/env/train.py").read_text()
def patch(old,new):
    global src
    assert src.count(old)==1
    src=src.replace(old,new)
patch('mode = os.environ["M46_PREFIX"]','mode = os.environ["M46_PREFIX"]\n    omit = os.environ["M46_OMIT"]\n    assert omit in ("none", "boundary", "placebo")')
patch('attention_mask(mode,dev)','attention_mask("early" if mode=="foreign_early" else mode,dev)')
src=src.replace('mode=="foreign"','mode in ("foreign","foreign_early")').replace('mode == "foreign"','mode in ("foreign","foreign_early")')
patch('        if fm is not None:   # filler tokens marked', '''        if omit != "none":
            assert lw is None and loss.shape == (8,512)
            start = 256 if omit == "boundary" else 192
            lm = torch.cat((loss[:, :start], loss[:, start+8:]),dim=1).mean()
        if fm is not None:   # filler tokens marked''')
patch('row.update(prefix_mode=mode','row.update(omit=omit, prefix_mode=mode')
(env/"train.py").write_text(src)
