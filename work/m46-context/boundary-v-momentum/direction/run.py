"""Probe actual Muon V displacements along a shared, unmodified cut trajectory."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MOVED = HERE.parent / "moved-cut"
sys.path.insert(0, str(MOVED / "independent"))
import run_independent as independent
from design import measures, read

engine = independent.engine
geo = engine.base["geo"]
opt = geo["opt"]
native = geo["RULE"]
region = engine.Region
original_pool = engine.ps.POOL
original_dir = engine.ps.DIR
original_control = engine.CONTROL
measure_steps = {16, 32, 64, 96, 128}


class LocalDirections(region):
    def __init__(self, cut, offset, items):
        super().__init__(cut, offset)
        self.items = items
        self.previous = self.running = None
        self.moves = {}
        self.measured = []

    def capture(self, model, loss):
        assert loss.shape == (8, 512) and self.pending is None
        p = model.blocks[0].attn.qkv.weight
        selected = []
        for begin in (self.cut, self.cut + 8):
            partial = loss[:, begin:begin+8].sum() / loss.numel()
            g = torch.autograd.grad(partial, p, retain_graph=True)[0]
            selected.append(g.detach().reshape(3, p.shape[1], -1)[2])
        self.pending = p, torch.stack(selected), None

    def rule(self, optimizer, gradient, weight, state, lr, parameter):
        tick = len(self.history) + 1
        # Only inspect the closed pass, which is executed second.
        if (optimizer.names[id(parameter)] != geo["NAME"] or tick not in measure_steps
                or len(self.frames) != 2):
            return native(optimizer, gradient, weight, state, lr, parameter)
        assert not self.moves and optimizer.cfg.mwd == 0
        baseline = native(optimizer, gradient, weight, {"m": state["m"].clone()}, lr, parameter)
        for length, signals in (("single", self.previous), ("accum", self.running)):
            for group, signal in zip(("front", "next"), signals):
                moment = state["m"].clone()
                moment[2].add_(signal)
                candidate = native(optimizer, gradient, weight, {"m": moment}, lr, parameter)
                # Optimizer subtracts its return value from the weight.
                self.moves[length, group] = (baseline[2] - candidate[2]).detach()
        actual = native(optimizer, gradient, weight, state, lr, parameter)
        assert torch.equal(actual, baseline)
        return actual

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        opened, closed = self.frames
        self.frames = []
        p = model.blocks[0].attn.qkv.weight
        m = optimizer.state[p]["m"][2]
        rate = 1 - optimizer.cfg.mom
        assert abs(rate - .05) < 1e-8
        full = saved[geo["NAME"]][1][2] - m
        err = engine.base["rel_error"](rate * (opened[1] - closed[1]), full)
        assert err < .001
        step = len(self.history) + 1
        if step in measure_steps:
            assert len(self.moves) == 4
            before = p.detach().clone()
            assert all(getattr(b.attn, "experiment_mask", None) is None for b in model.blocks)
            for (length, group), move in self.moves.items():
                assert move.norm() > 0
                output = geo["probe"](model, p, move, self.items)
                amplitude = .001 * before.reshape(3, p.shape[1], -1)[2].norm()
                fresh = before.reshape(3, p.shape[1], -1)[2]
                actual = (fresh + move * (amplitude / move.norm()) - fresh).norm()
                assert abs(float(actual / amplitude) - 1) < .0001
                assert torch.equal(before, p)
                self.measured.append(dict(step=step, length=length, group=group,
                                          displacement=move.norm().item(), **output))
            self.moves.clear()
        self.previous = rate * (opened[0] - closed[0])
        if self.running is None:
            self.running = self.previous.clone()
        else:
            self.running.mul_(optimizer.cfg.mom).add_(self.previous)
        self.history.append(dict(step=step, full_error=err))
        return 0.


def run(seed):
    fresh = seed >= 7300
    cut = 320 if fresh else 192
    data = MOVED / "independent" if fresh else MOVED
    engine.CONTROL = data if fresh else original_control
    engine.ps.DIR = data if fresh else original_dir
    engine.ps.POOL = independent.POOL if fresh else original_pool
    engine.expected.cache_clear()
    control = read(data / "runs" / f"{seed}-320-b{cut}-d-1.json")
    flags = control["probes"]["0"]["per_fact_ok"]
    ids = np.flatnonzero(np.array(list(flags)) == "1")
    geo["CASES"][seed] = {"ids": ids, "weights": np.ones(len(ids))}
    items = geo["questions"](seed)
    handle = LocalDirections(cut, 0, items)
    dest = HERE / "runs" / f"{seed}.json"
    complete = HERE / "runs" / f"{seed}-probes.json"
    if not complete.exists():
        # engine caches a completed trajectory. Use a unique path after a partial attempt.
        import time
        replay = HERE / "runs" / f"{seed}-replay-{time.time_ns()}.json"
        with patch.object(engine, "Region", lambda *_: handle), patch.dict(opt.RULES, muon=handle.rule), patch.object(engine, "name", lambda *_: replay):
            raw = engine.run(seed, 320, cut, 0, 128, stamp)
        assert raw["batch_hashes"] == control["batch_hashes"]
        assert raw["probes"]["0"] == control["probes"]["0"]
        difference = measures(raw, ids, 128) - measures(control, ids, 128)
        assert abs(difference[0]) <= .25 and abs(difference[1]) <= .025, difference
        assert len(handle.measured) == 20
        replay.replace(dest)
        engine.setup.dump(complete, dict(seed=seed, cut=cut, ids=ids.tolist(),
                                         replay_difference=difference.tolist(), rows=handle.measured))
    assert len(read(complete)["rows"]) == 20
    print(seed, "verified", flush=True)


if __name__ == "__main__":
    stamp = max(engine.setup.job.freeze(HERE / f) for f in ("PLAN.md", "run.py"))
    for seed in (*range(7301, 7309), *range(6201, 6209)):
        run(seed)

