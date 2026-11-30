import csv
import importlib.util
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
out=Path(__file__).resolve().parent
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def load_world(mod,seed,tk):
    return mod.FactWorld(tk,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
old=module(out.parent/"residual-positions/engine/env/facts.py","peoplefacts")
new=module(out/"read/env/facts.py","townfacts")
assert (out/"read/env/facts.py").read_bytes()==(out/"acquire/env/facts.py").read_bytes()
tk=Tokenizer.from_file(str(out/"read/data/fineweb_v1024/tokenizer.json"))
rows=[]
for seed in range(611,619):
    people=load_world(old,seed,tk);town=load_world(new,seed,tk)
    assert people.names==town.names and np.array_equal(people.k,town.k) and np.array_equal(people.occ,town.occ)
    for i,(rp,rt) in enumerate(zip(old.REL,new.REL,strict=True)):
        p,r=rp[0],rt[0]
        assert people.pools[p]==town.pools[r] and np.array_equal(people.vals[p],town.vals[r])
        assert all(town.prompt[j][i][0]!=people.prompt[j][i][0] for j in range(64))
        assert all(town.sent[j][i]==town.prompt[j][i][0]+town.prompt[j][i][1]+tk.encode(".").ids for j in range(64))
        a,b=town.prompt[0][i]
        rows.append(dict(seed=seed,attr=r,prompt=tk.decode(a),answer=tk.decode(b),total_questions=64))
with (out/"task-audit.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print("Example validated town item:",rows[0])
