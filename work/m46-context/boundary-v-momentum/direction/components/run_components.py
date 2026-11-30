"""Cross the first-layer read mask and upstream error on identical optimization states."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("direction_probe", HERE.parent / "run.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
engine, native, geo = probe.engine, probe.native, probe.geo
GROUPS = ("front", "next")
PARTS = ("read", "error", "both")


class Components(probe.LocalDirections):
    def __init__(self, cut, offset, items):
        super().__init__(cut, offset, items)
        self.running = {}
        self.tapped = None
        self.paired_x = None

    @contextmanager
    def installed(self):
        # The trainer creates its GPT internally; retain first-layer outputs just for this call.
        with super().installed():
            forward = engine.setup.GPT.forward
            def tap(model, *args, **kwargs):
                if not (model.training and torch.is_grad_enabled() and len(args) == 2 and args[0].shape == (8,512)):
                    return forward(model, *args, **kwargs)
                def save(module, inputs, output):
                    self.tapped = (inputs, output)
                h = model.blocks[0].attn.register_forward_hook(save)
                try:
                    return forward(model, *args, **kwargs)
                finally:
                    h.remove()
                    self.tapped = None
            with patch.object(engine.setup.GPT, "forward", tap):
                yield

    def capture(self, model, loss):
        attn = model.blocks[0].attn
        p = attn.qkv.weight
        args, output = self.tapped
        x, cos, sin = (a.detach() for a in args[:3])
        opened = len(self.frames) == 0
        assert opened == bool(attn.experiment_mask[self.cut, self.cut-1])
        if opened:
            self.paired_x = x.clone()
        else:
            assert torch.equal(self.paired_x, x)
            self.paired_x = None
        other = engine.mask_at(self.cut, "split" if opened else "continuous", x.device)
        with patch.object(attn, "experiment_mask", other):
            swapped = attn(x, cos, sin)
        components = []
        for start in (self.cut, self.cut+8):
            term = loss[:, start:start+8].sum() / loss.numel()
            normal, feedback = torch.autograd.grad(term, (p, output), retain_graph=True)
            cross = torch.autograd.grad(swapped, p, feedback.detach(), retain_graph=True)[0]
            components.append(torch.stack([v.detach().reshape(3, p.shape[1], -1)[2] for v in (normal,cross)]))
        self.pending = p, torch.stack(components), None

    def rule(self, optimizer, gradient, weight, state, lr, p):
        tick = len(self.history)+1
        if optimizer.names[id(p)] != geo["NAME"] or tick not in probe.measure_steps or len(self.frames) != 2:
            return native(optimizer, gradient, weight, state, lr, p)
        reference = native(optimizer, gradient, weight, {"m":state["m"].clone()}, lr, p)
        for key, addition in self.running.items():
            moment = state["m"].clone()
            moment[2].add_(addition)
            candidate = native(optimizer, gradient, weight, {"m":moment}, lr, p)
            self.moves[key] = reference[2]-candidate[2]
        actual = native(optimizer, gradient, weight, state, lr, p)
        assert torch.equal(reference, actual)
        return actual

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        opened, closed = self.frames
        self.frames = []
        p = model.blocks[0].attn.qkv.weight
        v = p.view(3, p.shape[1], -1)[2]
        rate = 1 - optimizer.cfg.mom
        full = saved[geo["NAME"]][1][2] - optimizer.state[p]["m"][2]
        full_err = engine.base["rel_error"](rate*(opened[1]-closed[1]),full)
        assert full_err < .001
        step = len(self.history)+1
        if step in probe.measure_steps:
            assert len(self.moves) == 6
            assert all(getattr(b.attn, "experiment_mask", None) is None for b in model.blocks)
            original = v.clone()
            model.eval()
            try:
                base = geo["score"](model, self.items).item()
                for group in GROUPS:
                    gains = {}
                    for part in PARTS:
                        displacement = self.moves[group, part]
                        v.copy_(original + displacement)
                        gains[part] = geo["score"](model, self.items).item()-base
                    v.copy_(original)
                    direct = geo["probe"](model, p, self.moves[group, "both"], self.items)
                    model.eval()
                    for a,b in (("read","error"),("error","read")):
                        share = .5 * (gains[a] + gains["both"] - gains[b])
                        self.measured.append(dict(step=step, group=group, part=a,
                                                  share=share, alone=gains[a], joint=gains["both"],
                                                  equal_joint=direct["half"]))
            finally:
                v.copy_(original)
                model.train()
            self.moves.clear()
        max_err = 0.
        for i,group in enumerate(GROUPS):
            oo, co = opened[0][i]  # Open error, two choices of read mask.
            cc, oc = closed[0][i]  # Closed error, same two choices in reverse order.
            read = (rate/2)*((oo-co)+(oc-cc))
            error = (rate/2)*((oo-oc)+(co-cc))
            both = rate*(oo-cc)
            max_err = max(max_err,engine.base["rel_error"](read+error,both))
            for part,value in zip(PARTS,(read,error,both)):
                key = group,part
                if key not in self.running:
                    self.running[key] = value.clone()
                else:
                    self.running[key].mul_(optimizer.cfg.mom).add_(value)
            max_err = max(max_err,engine.base["rel_error"](self.running[group,"read"]+self.running[group,"error"],self.running[group,"both"]))
        assert max_err < .001
        self.history.append(dict(step=step, closure=max_err, full_error=full_err))
        return 0.


def main():
    probe.stamp = max(engine.setup.job.freeze(HERE / n) for n in ("PLAN.md", "run_components.py"))
    with patch.object(probe, "LocalDirections", Components), patch.object(probe, "HERE", HERE):
        for seed in (*range(7301, 7309), *range(6201, 6209)):
            probe.run(seed)
            new = engine.read(HERE / "runs" / f"{seed}-probes.json")["rows"]
            past = engine.read(HERE.parent / "runs" / f"{seed}-probes.json")["rows"]
            for r in new:
                expected = next(t["half"] for t in past if t["length"]=="accum" and t["group"]==r["group"] and t["step"]==r["step"])
                assert abs(r["equal_joint"]-expected) < 1e-5


if __name__ == "__main__":
    main()
