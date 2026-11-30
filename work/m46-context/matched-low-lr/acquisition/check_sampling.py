"""Check separate acquisition runs' sampling state and rounded pre-acquisition loss."""
import json
from pathlib import Path
import numpy as np
import torch

out = Path(__file__).resolve().parent
rows = []
for seed in range(101,107):
    a,b = [torch.load(folder/f"trunk-{seed}.pt", map_location="cpu",weights_only=False)
           for folder in (out/"width128",out.parent/"width128")]
    assert a["rng"] == b["rng"] and a["frng"] == b["frng"]
    assert np.array_equal(a["last"],b["last"])
    assert a["bio"] == b["bio"] and a["hl"] == b["hl"] == 384
    assert [set(g) for g in a["seen"]] == [set(g) for g in b["seen"]]
    pre_a,pre_b = a["hist"][:128], b["hist"][:128]
    assert [r["step"] for r in pre_a] == [r["step"] for r in pre_b] == list(range(128))
    delta = max(abs(x["loss"]-y["loss"]) for x,y in zip(pre_a,pre_b))
    rows.append(dict(seed=seed, matching_web_and_fact_sampling_states=True,
                     biography_tokens=a["bio"], max_rounded_warmup_loss_difference=round(delta,6)))
(out/"sampling-check.json").write_text(json.dumps(rows,indent=2)+"\n")
print(rows)
