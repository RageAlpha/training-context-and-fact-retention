"""Exchange natural per-step V-weight displacement lengths between two sources."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "long-components"))
import run_long as previous

design = previous.design
engine = previous.engine
parts = previous.decomposition
SOURCES = ("error", "read")


class MatchedSource(previous.LongComponent):
    def __init__(self, cut, source, schedule):
        super().__init__(cut, 0, source)
        self.schedule = schedule
        self.shadow = None
        self.reference = None
        self.expected = None

    def rule(self, optimizer, gradient, weight, state, lr, p):
        if optimizer.names[id(p)] != parts.geo["NAME"] or len(self.frames) != 2:
            return parts.native(optimizer, gradient, weight, state, lr, p)
        assert optimizer.cfg.opt == "muon" and optimizer.cfg.mwd == 0
        if self.shadow is None:
            assert not self.history
            alt = {k: v.clone() for k, v in state.items()}
        else:
            alt = {"m": state["m"].clone()}
            alt["m"][2].copy_(self.shadow)
        baseline = parts.native(optimizer, gradient, weight, alt, lr, p)
        actual = parts.native(optimizer, gradient, weight, state, lr, p)
        self.shadow = alt["m"][2].clone()
        self.reference = weight[2] - baseline[2]
        self.expected = weight[2] - actual[2]
        return actual

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        n = len(self.history)
        p = model.blocks[0].attn.qkv.weight
        v = p.reshape(3, p.shape[1], -1)[2]
        assert torch.equal(v, self.expected)
        magnitude = super().patch(model, optimizer, saved)
        natural = v - self.reference
        size = natural.norm().item()
        target = size if self.schedule is None else self.schedule[n]
        if n == 0:
            assert target == size == 0
            applied, cosine = 0., 1.
        else:
            assert min(size, target) > 0
            if self.schedule is not None:
                v.copy_(self.reference + natural * (target/size))
            displacement = v - self.reference
            applied = displacement.norm().item()
            cosine = (torch.sum(natural*displacement)/(size*applied)).item()
            assert abs(applied/target-1) < .001 and cosine > .9999
        self.history[-1].update(natural=size, target=target, applied=applied, cosine=cosine)
        return magnitude


def path(seed, source, length):
    return HERE / "runs" / f"{seed}-{source}-{length}.json"


def main():
    stamp = max(engine.setup.job.freeze(HERE/n) for n in ("PLAN.md","run_trial.py","score.py"))
    design.configure()
    for seed in design.SEEDS:
        cut = 320 if seed < 8500 else 192
        control = design.read(engine.name(seed, 320, cut, -1))
        ids = np.flatnonzero(np.array(list(control["probes"]["0"]["per_fact_ok"]))=="1")
        for source, length in (("error","error"),("read","read"),("read","error"),("error","read")):
            natural = source == length
            schedule = None if natural else [r["applied"] for r in design.read(path(seed,length,length))["trace"]]
            handle = MatchedSource(cut, source, schedule)
            with patch.object(engine,"Region",lambda *_:handle), patch.object(engine,"name",lambda *_:path(seed,source,length)), patch.dict(parts.probe.opt.RULES,muon=handle.rule):
                raw = engine.run(seed,320,cut,0,128,stamp)
            assert raw["batch_hashes"] == control["batch_hashes"] and raw["probes"]["0"] == control["probes"]["0"]
            assert raw["checkpoint"] == control["checkpoint"] and len(raw["trace"]) == 128
            if natural:
                old = design.read(HERE.parent/"long-components"/"runs"/f"{seed}-0-{source}.json")
                a,b = previous.measures(raw, ids,128)-previous.measures(old,ids,128)
                assert abs(a)<=.25 and abs(b)<=.025, (seed,source,a,b)
        print(seed,"all four arms verified",flush=True)


if __name__ == "__main__":
    main()
