from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
corpus=np.memmap(out/"engine/data/fineweb_v1024/train.bin",dtype=np.uint16,mode="r")
ends=np.flatnonzero(corpus==0)
excluded=np.zeros(len(ends)+1,dtype=bool)
for source in (out.parent/"segment-length-512/starts",out.parent/"prefix-mechanism/loss-control/starts"):
    for seed in range(501,509):
        excluded[np.searchsorted(ends,np.load(source/f"{seed}.npy").ravel())]=True
folder=out/"starts"
folder.mkdir(exist_ok=True)
for seed in range(611,619):
    rng=np.random.default_rng([46128,seed])
    picked=[]
    while len(picked)<1024:
        offsets=rng.integers(0,len(corpus)-512,4096)
        docs=np.searchsorted(ends,offsets)
        keep=(~excluded[docs] & (docs==np.searchsorted(ends,offsets+512))
              & (corpus[offsets]!=0) & (corpus[offsets+512]!=0))
        picked.extend(offsets[keep])
    arr=np.array(picked[:1024],dtype=np.int64).reshape(128,8)
    path=folder/f"{seed}.npy"
    if path.exists(): assert np.array_equal(arr,np.load(path))
    else: np.save(path,arr)
