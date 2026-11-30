"""Check actual acquisition schedules and recompute the fact prompts across widths."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

out=Path(__file__).resolve().parent
engine=out.parent/"engine256"
sys.path.insert(0,str(engine/"env"))
from facts import FactWorld
tokenizer=Tokenizer.from_file(str(engine/"data/fineweb_v1024/tokenizer.json"))
old_prompts={r["seed"]:r for r in json.loads((out.parent/"mask-and-prompts.json").read_text())["prompts"]}
rows=[]
for seed in range(501,509):
    world=FactWorld(tokenizer,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
    questions=[world.sep+p+v for person in world.prompt for p,v in person]
    qhash=hashlib.sha256(json.dumps(questions).encode()).hexdigest()
    assert qhash==old_prompts[seed]["questions_sha256"] and len(questions)==320
    for acq in (64,256):
        pair=[torch.load(folder/f"acq{acq}"/f"trunk-{seed}.pt",map_location="cpu",weights_only=False) for folder in (out.parent,out)]
        a,b=pair
        assert a["rng"]==b["rng"] and a["frng"]==b["frng"]
        assert np.array_equal(a["last"],b["last"])
        assert a["seen"]==b["seen"] and a["bio"]==b["bio"] and a["hl"]==b["hl"]==384
        rows.append(dict(seed=seed,acquire=acq,biography_tokens=b["bio"],same_exposure_steps=True,
                         same_web_rng=True,same_fact_rng=True,questions_sha256=qhash,max_input=max(len(v)-1 for v in questions)))
(out/"exposure-audit.json").write_text(json.dumps(rows,indent=2)+"\n")
print(len(rows),"acquisition schedules verified; longest scored input",max(r["max_input"] for r in rows))
