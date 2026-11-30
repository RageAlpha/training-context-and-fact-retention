"""Replay the existing trainer up to a scheduled old-fact measurement."""
from contextlib import ExitStack, redirect_stdout
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import hashlib
import os
import runpy
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from design import CONTROL, PREVIOUS, SEEDS, WIDTHS, OFFSETS, common, measures, read
base = runpy.run_path(str(PREVIOUS / "run_boundary.py"))
setup, ps, ex = (base[k] for k in ("setup", "ps", "ex"))
import intervention

NATIVE_MASK = intervention.attention_mask

def mask_at(cut, mode, device):
    mask = NATIVE_MASK("continuous", device)
    if mode == "continuous":
        return mask
    assert mode == "split"
    mask[cut:, :cut] = False
    return mask

class Region(base["PartialMomentum"]):
    def __init__(self, cut, offset):
        super().__init__("selected")
        self.cut, self.start = cut, cut + offset

    def capture(self, model, loss):
        assert loss.shape == (8, 512) and self.pending is None
        weight = model.blocks[0].attn.qkv.weight
        width = weight.shape[1]
        def grad(total):
            g = torch.autograd.grad(total/loss.numel(), weight, retain_graph=True)[0].detach()
            return g.view(3, width, width)[2]
        begin, end = self.start, self.start + 8
        chosen = grad(loss[:, begin:end].sum())
        rest = None
        if len(self.history) % 8 == 0:
            rest = grad(loss[:, :begin].sum() + loss[:, end:].sum())
        self.pending = weight, chosen, rest

class Measured(Exception):
    """Reached the final scheduled probe with all desired observations saved."""

@lru_cache(maxsize=8)
def expected(seed):
    starts = np.load(ps.DIR / f"starts-{seed-1100}.npy")
    data = np.memmap(ps.POOL / "train.bin", np.uint16, "r")
    batches = data[starts[:, :, None] + np.arange(513)].astype(np.int64)
    assert batches.shape == (128, 8, 513) and not (batches == 0).any()
    return [hashlib.sha256(b[:, :-1].tobytes() + b[:, 1:].tobytes()).hexdigest() for b in batches]

def name(seed, width, cut, offset):
    return HERE / "runs" / f"{seed}-{width}-b{cut}-d{offset}.json"

def run(seed, width, cut, offset, steps, stamp):
    dest = name(seed, width, cut, offset)
    if dest.exists():
        raw = read(dest)
        assert raw["steps"] == steps and raw["started"] > stamp
        return raw
    ref = read(CONTROL / f"{seed}-{width}-acquire.json")
    cfg = ref["config"]
    starts = ps.DIR / f"starts-{seed-1100}.npy"
    os.environ.update(M46_WINDOW="128", M46_CUT="1", M46_PREFIX="split", M46_OMIT="none",
                      M46_STARTS=str(starts), RESIDUAL_ROUTE="plain", RESIDUAL_K="8")
    setup.job.train.DATASETS["fineweb_v1024"] = str(ps.POOL)
    web = torch.from_numpy(ex.runner.heldout(ps.POOL, seed)).cuda()
    web_scores, probes, swaps = {}, {}, []
    control = offset < 0
    part = None if control else Region(cut, offset)
    connected = mask_at(cut, "continuous", "cuda")
    blocked = mask_at(cut, "split", "cuda")
    assert blocked[cut-1, cut-2] and not blocked[cut, cut-1] and connected[cut, cut-1]
    assert blocked.sum() + 128*127//2 == connected.sum()
    if cut == 256:
        assert torch.equal(blocked, NATIVE_MASK("split", "cuda"))
    hashes = expected(seed)
    calls = 0
    cache = {}
    def mask(mode, device):
        return mask_at(cut, mode, device)

    def check_input(model, args):
        nonlocal calls
        if not model.training or len(args) != 2 or args[0].shape != (8, 512):
            return
        step = calls if control else calls//2
        assert step < steps
        x, y = (v.detach().cpu().contiguous().numpy().tobytes() for v in args)
        assert hashlib.sha256(x+y).hexdigest() == hashes[step]
        opened = not control and calls % 2 == 0
        for layer, block in enumerate(model.blocks):
            actual = block.attn.experiment_mask
            target = connected if opened and layer == 0 else blocked
            key = (id(actual), opened and layer == 0)
            if key not in cache:
                assert actual is not None and torch.equal(actual, target)
                cache[key] = actual
            assert bool(actual[cut, cut-1]) == (opened and layer == 0)
        calls += 1

    original_eval = setup.FactWorld.evaluate
    def evaluate(world, model, device, at):
        gap = at - world.w1
        result = original_eval(world, model, device, at)
        if gap in web_scores and gap not in probes:
            assert all(getattr(b.attn, "experiment_mask", None) is None for b in model.blocks)
            probes[gap] = {k: result[k] for k in ("per_fact_ok", "per_fact_bits")}
            if gap == steps:
                raise Measured
        return result

    # Use a class hook only for this run; the trainer constructs the model internally.
    forward = setup.GPT.forward
    def checked(model, *args, **kwargs):
        check_input(model, args)
        return forward(model, *args, **kwargs)

    started = time.time()
    assert started > stamp
    trainer = ex.runner.trainer("cut" if control else "qkv", web, web_scores, {}, swaps)
    if part:
        trainer.__globals__["splice"] = part.patch
    with ExitStack() as stack:
        stack.enter_context(patch.object(intervention, "attention_mask", mask))
        stack.enter_context(patch.object(setup.FactWorld, "evaluate", evaluate))
        stack.enter_context(patch.object(setup.GPT, "forward", checked))
        if part:
            stack.enter_context(part.installed())
        log = stack.enter_context(dest.with_suffix(".log").open("w"))
        stack.enter_context(redirect_stdout(log))
        try:
            trainer(setup.job.args(cfg, dest.stem, dest.with_suffix(".unexpected")))
        except Measured:
            pass
        else:
            raise RuntimeError("Did not stop at the scheduled probe")
    assert calls == steps * (1 if control else 2)
    assert sorted(probes) == sorted(web_scores) == list(range(0, steps+1, 8))
    assert all(probes[0][k] == ref["probes"]["0"][k] for k in probes[0])
    assert len(swaps) == (0 if control else steps)
    raw = dict(seed=seed, width=width, cut=cut, offset=offset, steps=steps,
               started=started, finished=time.time(), probes=probes, web=web_scores,
               checked_forwards=calls, batch_hashes=hashes[:steps],
               trace=part.history if part else [], checkpoint=cfg["gckpt"])
    setup.dump(dest, raw)
    return read(dest)

def main():
    stamp = max(setup.job.freeze(HERE/n) for n in ("PLAN.md", "design.py", "predictions.csv", "run_moved_v2.py"))
    (HERE/"runs").mkdir(exist_ok=True)
    for w in WIDTHS:
        for d in (-1, 0):
            s = SEEDS[0]
            raw = run(s, w, 256, d, 16, stamp)
            prior = read(CONTROL/f"{s}-{w}-none.json") if d < 0 else read(PREVIOUS/f"{s}-{w}-front8.json")
            err = measures(raw, common(s), 16) - measures(prior, common(s), 16)
            print("replay", w, d, err.tolist(), flush=True)
            assert abs(err[0]) <= .25 and abs(err[1]) <= .025
    for s in SEEDS:
        for w in WIDTHS:
            for cut in (128, 192):
                for d in (-1, *OFFSETS):
                    steps = 128 if w == 320 and cut == 192 and d != 8 else 16
                    run(s, w, cut, d, steps, stamp)
        print(s, "complete", flush=True)

if __name__ == "__main__":
    main()
