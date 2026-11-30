"""Equal absolute V-weight displacements over whole trajectories on fresh models."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import replicate_v2 as design

HERE = design.HERE
engine = design.engine
spec = importlib.util.spec_from_file_location("direction_probe", HERE.parent / "run.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
native = probe.native
NAME = probe.geo["NAME"]


class EqualWeight(probe.region):
    def __init__(self, cut, offset, length):
        super().__init__(cut, offset)
        self.length = length
        self.signal = None
        self.move = None
        self.target = None

    def rule(self, optimizer, gradient, weight, state, lr, p):
        if optimizer.names[id(p)] != NAME or self.signal is None or len(self.frames) != 2:
            return native(optimizer, gradient, weight, state, lr, p)
        moment = state["m"].clone()
        moment[2].add_(self.signal)
        alternative = native(optimizer, gradient, weight, {"m":moment}, lr, p)
        baseline = native(optimizer, gradient, weight, state, lr, p)
        assert self.move is None and optimizer.cfg.mwd == 0
        self.move = baseline[2] - alternative[2]
        return baseline

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        opened, closed = self.frames
        self.frames = []
        p = model.blocks[0].attn.qkv.weight
        v = p.view(3, p.shape[1], -1)[2]
        rate = 1 - optimizer.cfg.mom
        full = saved[NAME][1][2] - optimizer.state[p]["m"][2]
        full_err = engine.base["rel_error"](rate * (opened[1] - closed[1]), full)
        assert full_err < .001
        correction = rate * (opened[0] - closed[0])
        if self.signal is None:
            assert not self.history and self.move is None
            self.target = .001 * v.norm().item()
            size = actual = 0.
        else:
            before = v.clone()
            size = self.move.norm().item()
            assert size > 0 and self.target > 0
            v.add_(self.move, alpha=self.target/size)
            actual = (v-before).norm().item()
            assert abs(actual/self.target - 1) < .0001
            self.move = None
        if self.signal is None or self.length == "single":
            self.signal = correction
        else:
            self.signal.mul_(optimizer.cfg.mom).add_(correction)
        self.history.append(dict(target=self.target, actual=actual, natural=size, full_err=full_err))
        return actual


def main():
    freeze = engine.setup.job.freeze
    stamp = max(freeze(HERE/n) for n in ("DIRECTION-PLAN.md", "causal.py", "schedules.csv"))
    design.configure()
    output = HERE / "equal"
    output.mkdir(exist_ok=True)
    for s in design.SEEDS:
        cut = 320 if s < 8500 else 192
        control = design.read(HERE / "runs" / f"{s}-320-b{cut}-d-1.json")
        target = None
        for length in ("single", "accum"):
            for offset in (0, 8):
                dest = output / f"{s}-{length}-d{offset}.json"
                handle = EqualWeight(cut, offset, length)
                with patch.object(engine, "Region", lambda *_: handle), patch.dict(probe.opt.RULES, muon=handle.rule), patch.object(engine, "name", lambda *_: dest):
                    raw = engine.run(s, 320, cut, offset, 128, stamp)
                assert raw["batch_hashes"] == control["batch_hashes"] and raw["probes"]["0"] == control["probes"]["0"]
                sizes = np.array([r["actual"] for r in raw["trace"]])
                assert sizes[0] == 0 and sizes[1:].min() > 0
                if target is None:
                    target = raw["trace"][0]["target"]
                assert target == raw["trace"][0]["target"]
                np.testing.assert_allclose(sizes[1:], target, rtol=.0001)
        print(s, "equal V steps verified", flush=True)


if __name__ == "__main__":
    main()
