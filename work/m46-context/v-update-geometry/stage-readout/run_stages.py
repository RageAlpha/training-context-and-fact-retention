from pathlib import Path
import math
import runpy

import torch

DIR = Path(__file__).resolve().parent
parent = runpy.run_path(str(DIR.parent / "readout.py"))
geo = parent["geo"]
ex, setup, ps, opt = (geo[k] for k in ("ex", "setup", "ps", "opt"))
Intervention = geo["Intervention"]
STAGES = ("value", "mix", "output")


@torch.no_grad()
def measure(model, p, displacement, items):
    x, y, z = items
    mask = y >= 0
    valid = mask.flip([1]).cumsum(1).flip([1]) > 0
    mass = (valid * z[:, None])[:, :, None]
    w = p.shape[1]
    att = model.blocks[0].attn
    v = p.view(3, w, w)[2]
    original = v.clone()
    weight = z[:, None].expand_as(y)[mask].double()
    assert all(getattr(b.attn, "experiment_mask", None) is None for b in model.blocks)

    def length(t):
        return (mass * t.float().square()).sum().sqrt().item()

    def forward(at=None, change=None, full=False):
        cache = {}
        def values(module, args, out):
            if at == "value":
                out = torch.cat((out[..., :2*w], out[..., 2*w:] + change), -1)
            cache["value"] = out[..., 2*w:]
            if full:
                cache["qk"] = out[..., :2*w]
            return out

        def mixing(module, args):
            mixed = args[0]
            if at == "mix":
                mixed = mixed + change
            cache["mix"] = mixed
            return (mixed,)

        def output(module, args, out):
            if at == "output":
                out = out + change
            cache["output"] = out
            return out

        hooks = [att.qkv.register_forward_hook(values), att.o.register_forward_pre_hook(mixing),
                 att.register_forward_hook(output)]
        try:
            odds = parent["odds"](model, items)
            result = parent["logprob"](odds) @ weight
        finally:
            for hook in hooks:
                hook.remove()
        return result.item(), cache

    def signal(a, b):
        return {k:(a[k]-b[k]) / 2 for k in STAGES}

    def diagonal(qk, values, mixed):
        # Sum of squared contributions from individual source tokens for each head.
        seq = x.shape[1]
        heads, dim = att.h, att.dh
        q, k = qk.reshape(*x.shape, 2, heads, dim).permute(2, 0, 3, 1, 4)
        rope = type(att).forward.__globals__["rope"]
        co, si = model.cos[:seq], model.sin[:seq]
        logits = rope(q, co, si) @ rope(k, co, si).transpose(-1, -2) / math.sqrt(dim)
        blocked = torch.ones(seq, seq, dtype=torch.bool, device=x.device).triu(1)
        weights = logits.masked_fill(blocked, -torch.inf).softmax(-1)
        value_heads = values.reshape(*x.shape, heads, dim).transpose(1, 2)
        rebuilt = (weights @ value_heads).transpose(1, 2).reshape_as(mixed)
        relerr = length(rebuilt - mixed) / length(mixed)
        assert relerr < .002, relerr
        energies = weights.square() @ value_heads.square().sum(-1, keepdim=True)
        diag = (mass[..., 0] * energies.squeeze(-1).sum(1)).sum().item()
        return dict(diagonal_norm=math.sqrt(diag), coherence=length(mixed)**2 / diag,
                    reconstruction_error=relerr)

    model.eval()
    try:
        _, base = forward(full=True)
        move = displacement * (.001 * original.norm() / displacement.norm())
        v.copy_(original + move)
        plus, a = forward()
        v.copy_(original - move)
        minus, b = forward()
        v.copy_(original)
        changes = signal(a, b)
        result = dict(direct=(plus-minus)/2, stages={})
        denom = math.sqrt(mass.sum().item() * w)
        for k in STAGES:
            mag, ref = length(changes[k]), length(base[k])
            rel = mag / ref
            rp, _ = forward(k, changes[k])
            rm, _ = forward(k, -changes[k])
            equal = changes[k] * (.001 / rel)
            ep, first = forward(k, equal)
            em, second = forward(k, -equal)
            observed = signal(first, second)
            achieved = length(observed[k]) / ref
            assert abs(achieved-.001) < 1e-7
            error = abs((rp-rm)/2-result["direct"])
            assert error < 2e-5, (k, error)
            result["stages"][k] = dict(relative=rel, rms=mag/denom, baseline_rms=ref/denom,
                matched_size=achieved, matched_final=length(observed["output"])/length(base["output"]),
                matched_bits=(ep-em)/2, replay_error=error)
        result["original_mix"] = diagonal(base["qk"], base["value"], base["mix"])
        result["changed_mix"] = diagonal(base["qk"], changes["value"], changes["mix"])
        return result
    finally:
        v.copy_(original)
        model.train()


def dest(w, seed, dose, arm):
    return DIR / f"{seed}-{w}.json"


def main():
    stamp = max(setup.job.freeze(DIR / n) for n in ("PLAN.md", "run_stages.py"))
    Intervention.patch.__wrapped__.__globals__["probe"] = measure
    ex.path = dest
    ex.instrument_margins()
    for seed in geo["CASES"]:
        for w in setup.WIDTHS:
            dose = geo["DOSES"][str(w)]
            trace = DIR / f"{seed}-{w}-stages.json"
            if not trace.exists():
                handle = Intervention(w, seed, "control", None)
                assert not dest(w,seed,dose,"control").exists()
                ex.splice = lambda arm: handle.patch
                opt.RULES["muon"] = handle.rule
                try:
                    raw = ex.run(w, seed, dose, "control")
                finally:
                    opt.RULES["muon"] = geo["RULE"]
                setup.dump(trace, [r for r in handle.rows if "probe" in r])
            raw = setup.job.load(dest(w,seed,dose,"control"))
            ref = setup.job.load(ps.new_result(w,seed,dose,"none"))
            assert raw["started"] > stamp
            assert all(raw[k]==ref[k] for k in ("fed_sha256","phase2_hash","config"))
            assert raw["probes"]["0"]==ref["probes"]["0"]
            assert [r["step"] for r in setup.job.load(trace)] == list(range(16,129,16))
        print(seed, "verified", flush=True)

if __name__=="__main__":
    main()
