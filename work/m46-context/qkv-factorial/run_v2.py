"""A complete, paired Q/K/V factorial using the historical counterfactual trainer."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
TOP = OUT.parent
sys.path.insert(0, str(TOP / "cumulative-first-layer-swap"))
from run_trial import args, heldout, load, train, trainer

ARMS = ("none", "q", "k", "v", "qk", "qv", "kv", "qkv")
DEV = [(320, s) for s in range(3901, 3909)]
TEST = ([(320, s) for s in range(1901, 1909)] +
        [(w, s) for s in range(611, 619) for w in (256, 384)])
RAW = OUT / "runs"

def freeze(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rel = str(path.relative_to(TOP))
    ledger = TOP / "FREEZE.md"
    matches = [l.split() for l in ledger.read_text().splitlines()
               if l.split() and l.split()[-1] == rel]
    if matches:
        [(stamp, expected, _)] = matches
        assert digest == expected
    else:
        stamp = datetime.now(timezone.utc).isoformat()
        with ledger.open("a") as f:
            f.write(f"{stamp} {digest} {rel}\n")
    return datetime.fromisoformat(stamp).timestamp()

def inputs(width, seed):
    old = TOP / "residual-positions"
    pool = old / "engine/data/fineweb_v1024"
    if width == 320:
        if seed >= 3900:
            base = TOP / "fresh-layer-reading"
            pool = base / "reading-corpus"
        else:
            base = TOP / "prospective-320-first8"
        control = TOP / f"cumulative-first-layer-swap/{seed}/cut.json"
        starts = base / f"starts/{seed}.npy"
    else:
        base = TOP / ("width256-320/256" if width == 256 else "width384-first4")
        control = base / f"runs/split-none/{seed}.json"
        starts = old / f"starts/{seed}.npy"
    return pool, starts, load(control)

def block_swap(arm):
    # Linear stores output rows as [Q; K; V]. Muon keeps 3 matrices in this order.
    @torch.no_grad()
    def swap(model, optimizer, saved):
        name = "blocks.0.attn.qkv.weight"
        assert list(saved) == [name]
        p = model.blocks[0].attn.qkv.weight
        width = p.shape[1]
        assert p.shape == (3 * width, width)
        params = p.view(3, width, width)
        mom = optimizer.state[p]["m"]
        donor_w, donor_m = saved[name]
        assert mom.shape == donor_m.shape == params.shape
        donor_w = donor_w.view_as(params)
        indices = [i for i, part in enumerate("qkv") if part in arm]
        keep = [i for i in range(3) if i not in indices]
        before_w, before_m = params[keep], mom[keep]
        norm = torch.linalg.vector_norm(params[indices] - donor_w[indices]).item()
        for i in indices:
            params[i].copy_(donor_w[i])
            mom[i].copy_(donor_m[i])
        assert torch.equal(params[indices], donor_w[indices]) and torch.equal(mom[indices], donor_m[indices])
        assert torch.equal(params[keep], before_w) and torch.equal(mom[keep], before_m)
        assert norm > 0
        return norm
    return swap

def path(width, seed, arm):
    return RAW / f"w{width}-s{seed}" / f"{arm}.json"

def run(width, seed, arm, stamp):
    dest = path(width, seed, arm)
    if dest.exists():
        assert load(dest)["started"] > stamp
        return
    pool, starts, ref = inputs(width, seed)
    cfg = ref["config"]
    assert cfg["seed"] == cfg["fseed"] == seed and cfg["d_model"] == width
    assert cfg["n_layers"] == 3 and cfg["mlr"] * cfg["glrx"] == .001
    arr = heldout(pool, seed)
    web_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    if "web_sha256" in ref:
        assert web_sha == ref["web_sha256"]
    train.DATASETS["fineweb_v1024"] = str(pool)
    os.environ.update(M46_WINDOW="128", M46_CUT="1", M46_PREFIX="split", M46_OMIT="none",
                      M46_STARTS=str(starts), RESIDUAL_ROUTE="plain", RESIDUAL_K="8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    if tmp.exists():
        tmp.rename(tmp.with_suffix(f".interrupted-{time.time_ns()}"))
    curve, first, trace = {}, {}, []
    launch = trainer("cut" if arm == "none" else "qkv", torch.from_numpy(arr).cuda(), curve, first, trace)
    launch.__globals__["splice"] = block_swap(arm)
    started = time.time()
    assert started > stamp
    with dest.with_suffix(".log").open("w") as log, redirect_stdout(log):
        launch(args(cfg, f"qkv-{width}-{seed}-{arm}", tmp))
    result = load(tmp)
    assert all(result[k] == ref[k] for k in ("config","phase2_hash","fed_sha256"))
    assert result["probes"]["0"] == ref["probes"]["0"]
    assert sorted(map(int,result["probes"])) == sorted(curve) == list(range(0,129,8))
    assert (result["window"], result["training_span"], result["training_rows"]) == (128,512,8)
    assert len(trace) == (0 if arm == "none" else 128)
    historical = None
    if arm == "none":
        historical = ref
    elif width == 320 and arm == "qkv":
        old = TOP / f"first-layer-qkv-o/{seed}/qkv.json"
        if old.exists():
            historical = load(old)
    if historical is not None:
        result["replay_flips"] = sum(sum(a!=b for a,b in zip(p["per_fact_ok"],historical["probes"][t]["per_fact_ok"]))
                                     for t,p in result["probes"].items())
        result["replay_web_difference"] = result["val_loss"]-historical["val_loss"]
    result.update(arm=arm, started=started, finished=time.time(), swap_norms=trace, first_check=first,
                  web_curve=curve, web_sha256=web_sha, replay=historical is not None)
    tmp.write_text(json.dumps(result))
    tmp.replace(dest)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev","test"])
    stage = parser.parse_args().stage
    for name in ("PLAN.md", "run.py", "REPLAY.md", "run_v2.py"):
        freeze(OUT/name)
    stamp = freeze(OUT/"PLAN.md")
    if stage == "test":
        pred = OUT / "predictions.jsonl"
        assert len(pred.read_text().splitlines()) == 160
        stamp = freeze(pred)
    for width, seed in DEV if stage == "dev" else TEST:
        for arm in ARMS:
            run(width, seed, arm, stamp)
        train._CK.clear()
        print(f"{width=} {seed=} verified", flush=True)

if __name__ == "__main__":
    main()
