import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from stats import OUT, data_for, delta, eq, show, write_csv
p=argparse.ArgumentParser();p.add_argument("--k",type=int,required=True);k=p.parse_args().k
arm=f"foreign-{k}"
near=f"near-{k}"
data,rows,docs=data_for("confirmation",("split-boundary",near,arm))
corpus=np.memmap(OUT/"engine/data/fineweb_v1024/train.bin",mode="r",dtype=np.uint16)
ends=np.flatnonzero(corpus==0)
for s in range(611,619):
    raw=json.loads((OUT/f"confirmation/{arm}/{s}.json").read_text())
    assert (raw["route"],raw["boundary_k"],raw["omit"])==("near",k,"boundary")
    starts=np.load(OUT/f"starts/{s}.npy")
    h=hashlib.sha256()
    for batch,shift in zip(starts,raw["foreign_shifts"],strict=True):
        doc=np.searchsorted(ends,batch)
        idx=(np.arange(8)-shift)%8
        assert np.all(doc!=doc[idx])
        xy=corpus[batch[:,None]+np.arange(513)].astype(np.int64)
        for d in (0,1):
            raw_tokens=xy[:,d:d+512]
            swapped=raw_tokens.copy()
            swapped[:,:256]=raw_tokens[idx,:256]
            assert np.array_equal(swapped[:,256:],raw_tokens[:,256:])
            h.update(swapped.tobytes())
    assert h.hexdigest()==raw["foreign_sha256"]
diff=delta(data,near,arm)
lines=[f"第9..{k}个位置；其余位置仍按隔断条件训练，前8个不计损失。仅互换计算这些损失时所见的前半篇文章。",
       "真前文减他篇前文，90%配对区间　"+show(diff,.90),
       "他篇前文减隔断，95%配对区间　"+show(delta(data,arm,"split-boundary")),
       f"达到±1个百分点实用等效界限：{eq(diff)}。每批验证前半来自另一文档，后半输入和目标完全一致。"]
write_csv(out/f"arms-{k}.csv",rows)
(out/f"RESULTS-{k}.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
