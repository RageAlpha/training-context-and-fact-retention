"""Inject one symmetric source of the V momentum correction throughout training."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prospective"))
import replicate_v2 as design
sys.path.insert(0, str(HERE.parent / "components"))
import run_components as decomposition
from score_natural import measures

engine = design.engine
assert engine is decomposition.engine


class LongComponent(decomposition.Components):
    def __init__(self, cut, offset, source):
        super().__init__(cut, offset, None)
        self.index = {0: 0, 8: 1}[offset]
        self.source = source

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        opened, closed = self.frames
        self.frames = []
        weight = model.blocks[0].attn.qkv.weight
        moment = optimizer.state[weight]["m"][2]
        rate = 1 - optimizer.cfg.mom
        full = saved[decomposition.geo["NAME"]][1][2] - moment
        relative = engine.base["rel_error"]
        full_error = relative(rate*(opened[1] - closed[1]), full)
        oo, co = opened[0][self.index]
        cc, oc = closed[0][self.index]
        read_signal = (rate/2) * ((oo-co) + (oc-cc))
        feedback = (rate/2) * ((oo-oc) + (co-cc))
        joint = rate * (oo-cc)
        closure = relative(read_signal + feedback, joint)
        addition = {"read": read_signal, "error": feedback, "both": joint}[self.source]
        before = moment.clone()
        moment.add_(addition)
        applied_error = relative(moment-before, addition)
        assert max(full_error, closure, applied_error) < .001
        magnitude = addition.norm().item()
        self.history.append(dict(full_error=full_error, closure=closure, applied_error=applied_error,
                                 magnitude=magnitude, step=len(self.history)+1))
        return magnitude


def run(seed, cut, offset, source, stamp):
    file = HERE / "runs" / f"{seed}-{offset}-{source}.json"
    with patch.object(engine, "Region", lambda c,d: LongComponent(c,d,source)), patch.object(engine, "name", lambda *_:file):
        raw = engine.run(seed, 320, cut, offset, 128, stamp)
    assert raw["offset"] == offset and raw["cut"] == cut and len(raw["trace"]) == 128
    return raw


def main():
    stamp = max(engine.setup.job.freeze(HERE / n) for n in ("PLAN.md","run_long.py","score.py"))
    design.configure()
    for seed in design.SEEDS:
        cut = 320 if seed < 8500 else 192
        baseline = design.read(engine.name(seed,320,cut,-1))
        ids = np.flatnonzero(np.array(list(baseline["probes"]["0"]["per_fact_ok"])) == "1")
        for offset in (0,8):
            sources = ("both","error","read") if seed in (8401,8501) else ("error","read")
            for source in sources:
                raw = run(seed,cut,offset,source,stamp)
                assert raw["checkpoint"] == baseline["checkpoint"] and raw["batch_hashes"] == baseline["batch_hashes"]
                assert raw["probes"]["0"] == baseline["probes"]["0"]
                if source == "both":
                    historical = design.read(engine.name(seed,320,cut,offset))
                    a,b = measures(raw,ids,128)-measures(historical,ids,128)
                    assert abs(a)<=.25 and abs(b)<=.025, (a,b)
        print(seed, "verified", flush=True)


if __name__ == "__main__":
    main()
