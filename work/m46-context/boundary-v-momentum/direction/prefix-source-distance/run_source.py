"""Restrict first-layer source positions for the same eight target losses."""
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import hashlib
import os
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prospective"))
import replicate_v2 as design

engine = design.engine
setup = engine.setup
runner = engine.ex.runner
ARMS = ("near", "far", "all")
STEPS = list(range(0,129,8))


def masks_for(cut, arm):
    native = engine.mask_at(cut, "continuous", "cuda")
    closed = engine.mask_at(cut, "split", "cuda")
    opened = closed.clone()
    source = {"near": slice(cut-16,cut), "far": slice(cut-80,cut-64), "all": slice(0,cut)}[arm]
    opened[cut:cut+8,source] = native[cut:cut+8,source]
    rows, cols = torch.where(opened != closed)
    assert torch.all((rows >= cut) & (rows < cut+8) & (cols < cut))
    assert torch.equal(opened & closed, closed) and torch.equal(opened & native, opened)
    for q in range(cut,cut+8):
        if arm == "all":
            expected = list(range(q-127, cut))
        else:
            end = cut if arm == "near" else cut-64
            expected = list(range(end-16,end))
        assert cols[rows == q].tolist() == expected
    return closed, opened


def run(seed, arm, stamp):
    cut = 320 if seed < 8500 else 192
    dest = HERE / "runs" / f"{seed}-{arm}.json"
    if dest.exists():
        done = design.read(dest)
        assert done["started"] > stamp and done["steps"] == 128 and done["arm"] == arm
        return
    ref = design.read(design.HERE/f"{seed}-320-acquire.json")
    baseline = design.read(design.HERE/"runs"/f"{seed}-320-b{cut}-d-1.json")
    cfg = ref["config"]
    hashes = engine.expected(seed)
    assert hashes == baseline["batch_hashes"] and cfg["gckpt"] == baseline["checkpoint"]
    os.environ.update(M46_WINDOW="128", M46_CUT="1", M46_PREFIX="split", M46_OMIT="none",
                      M46_STARTS=str(design.HERE/f"starts-{seed-1100}.npy"), RESIDUAL_ROUTE="plain", RESIDUAL_K="8")
    setup.job.train.DATASETS["fineweb_v1024"] = str(design.POOL)
    web = torch.from_numpy(runner.heldout(design.POOL,seed)).cuda()
    closed, opened = masks_for(cut, arm)
    def mask(mode, device):
        return {"split":closed,"continuous":opened}[mode]
    part = engine.Region(cut, 0)
    curve, probes, swaps, losses = {}, {}, [], []
    train = runner.trainer("qkv", web, curve, {}, swaps)
    train.__globals__["splice"] = part.patch
    forward = setup.GPT.forward
    def checked(model, *args, **kwargs):
        training_batch = model.training and len(args)==2 and args[0].shape==(8,512)
        if training_batch:
            count = len(losses)
            assert count < 256 and len(model.blocks) == 3
            for idx, block in enumerate(model.blocks):
                expected = opened if idx==0 and count%2==0 else closed
                assert torch.equal(block.attn.experiment_mask, expected)
            stream = b"".join(x.detach().contiguous().cpu().numpy().tobytes() for x in args)
            assert hashlib.sha256(stream).hexdigest() == hashes[count//2]
        result = forward(model, *args, **kwargs)
        if training_batch:
            losses.append(result[1][:,cut:cut+8].detach().float().mean().item())
        return result
    evaluate = setup.FactWorld.evaluate
    def observe(world, model, device, at):
        stats = evaluate(world, model, device, at)
        step = at-world.w1
        if step in curve and step not in probes:
            assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
            probes[step] = {k:stats[k] for k in ("per_fact_ok","per_fact_bits")}
            if step==128:
                raise engine.Measured
        return stats
    started = time.time()
    assert started > stamp
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine.intervention,"attention_mask",mask))
        stack.enter_context(patch.object(setup.GPT,"forward",checked))
        stack.enter_context(patch.object(setup.FactWorld,"evaluate",observe))
        stack.enter_context(part.installed())
        log = stack.enter_context(dest.with_suffix(".log").open("w"))
        stack.enter_context(redirect_stdout(log))
        try:
            train(setup.job.args(cfg, dest.stem, dest.with_suffix(".unexpected")))
        except engine.Measured:
            pass
        else:
            raise RuntimeError("missing final probe")
    assert len(losses)==256 and len(swaps)==len(part.history)==128
    assert probes[0]==baseline["probes"]["0"] and sorted(probes)==sorted(curve)==STEPS
    raw = dict(seed=seed, arm=arm, cut=cut, steps=128, started=started, checkpoint=cfg["gckpt"],
               batch_hashes=hashes, probes=probes, web=curve, trace=part.history, target_losses=losses,
               added_links=int((opened!=closed).sum().item()))
    tmp = dest.with_suffix(".partial")
    setup.dump(tmp,raw)
    tmp.replace(dest)


if __name__ == "__main__":
    stamp = max(setup.job.freeze(HERE/n) for n in ("PLAN.md","run_source.py","score_source.py"))
    design.configure()
    for seed in design.SEEDS:
        for arm in ARMS:
            run(seed, arm, stamp)
        print(seed, "verified", flush=True)
