"""Run the missing cell of the paired context by first-layer V experiment."""
from contextlib import ExitStack, redirect_stdout
import hashlib
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "v-recovery"
sys.path.insert(0, str(PREVIOUS))
from run_recovery import design, engine, runner, setup, swap_only_v, trainer_for_all_layers


def run(seed, build, stamp):
    cut = 320 if seed < 8500 else 192
    dest = HERE / "runs" / f"{seed}-reverse.json"
    if dest.exists():
        saved = design.read(dest)
        assert saved["seed"] == seed and saved["steps"] == 128 and saved["started"] > stamp
        return
    cfg = design.read(design.HERE / f"{seed}-320-acquire.json")["config"]
    ref = design.read(PREVIOUS / "runs" / f"{seed}-v.json")
    hashes = engine.expected(seed)
    assert ref["checkpoint"] == cfg["gckpt"] and ref["batch_hashes"] == hashes and ref["cut"] == cut
    os.environ.update(M46_WINDOW="128", M46_CUT="1", M46_PREFIX="split", M46_OMIT="none",
                      M46_STARTS=str(design.HERE / f"starts-{seed-1100}.npy"), RESIDUAL_ROUTE="plain", RESIDUAL_K="8")
    setup.job.train.DATASETS["fineweb_v1024"] = str(design.POOL)
    web = torch.from_numpy(runner.heldout(design.POOL, seed)).cuda()
    curve, probes, swaps = {}, {}, []
    # The existing 'rest' arm uses a blocked donor followed by a connected recipient.
    train = build("rest", web, curve, {}, swaps)
    train.__globals__["selected_names"] = {"blocks.0.attn.qkv.weight"}
    train.__globals__["splice"] = swap_only_v
    modes = ("split", "continuous")
    masks = [engine.mask_at(cut, mode, "cuda") for mode in modes]
    assert not torch.equal(*masks)
    calls = 0
    original = setup.GPT.forward

    def verify_forward(model, *args, **kwargs):
        nonlocal calls
        if model.training and len(args) == 2 and args[0].shape == (8, 512):
            assert calls < 256 and len(model.blocks) == 3
            assert all(torch.equal(b.attn.experiment_mask, masks[calls % 2]) for b in model.blocks)
            xy = b"".join(val.detach().cpu().contiguous().numpy().tobytes() for val in args)
            assert hashlib.sha256(xy).hexdigest() == hashes[calls // 2]
            calls += 1
        return original(model, *args, **kwargs)

    evaluate = setup.FactWorld.evaluate

    def observe(world, model, device, at):
        result = evaluate(world, model, device, at)
        gap = at - world.w1
        if gap in curve and gap not in probes:
            assert all(getattr(b.attn, "experiment_mask", None) is None for b in model.blocks)
            probes[gap] = {key: result[key] for key in ("per_fact_ok", "per_fact_bits")}
            if gap == 128:
                raise engine.Measured
        return result

    started = time.time()
    assert started > stamp
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine.intervention, "attention_mask", lambda mode, dev: engine.mask_at(cut, mode, dev)))
        stack.enter_context(patch.object(setup.GPT, "forward", verify_forward))
        stack.enter_context(patch.object(setup.FactWorld, "evaluate", observe))
        log = stack.enter_context(dest.with_suffix(".log").open("w"))
        stack.enter_context(redirect_stdout(log))
        try:
            train(setup.job.args(cfg, dest.stem, dest.with_suffix(".unexpected")))
        except engine.Measured:
            pass
        else:
            raise RuntimeError("final measurement missing")
    assert calls == 256 and len(swaps) == 128
    assert sorted(probes) == sorted(curve) == list(range(0, 129, 8))
    assert probes[0] == ref["probes"]["0"]
    np.testing.assert_allclose(swaps[0], ref["swaps"][0], rtol=2e-5, atol=1e-8)
    setup.dump(dest, dict(seed=seed, arm="reverse", cut=cut, steps=128, probes=probes, web=curve, started=started,
                          checkpoint=cfg["gckpt"], batch_hashes=hashes, forwards=calls, swaps=swaps))


if __name__ == "__main__":
    stamp = max(setup.job.freeze(HERE / name) for name in ("PLAN.md", "run_reverse.py", "score_reverse.py"))
    design.configure()
    build = trainer_for_all_layers()
    for seed in design.SEEDS:
        run(seed, build, stamp)
        print(seed, "verified", flush=True)
