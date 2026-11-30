"""Present the same source representations to the same eight queries at either RoPE position."""
from pathlib import Path
from unittest.mock import patch
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "prefix-source-distance"))
import run_source as old

CELLS = [(origin, slot) for origin in ("near","far") for slot in ("near","far")]


def run(seed, origin, slot, stamp):
    folder = HERE / f"{origin}-at-{slot}"
    (folder/"runs").mkdir(parents=True, exist_ok=True)
    dest = folder/"runs"/f"{seed}-{slot}.json"
    if dest.exists():
        r = old.design.read(dest)
        assert r["started"] > stamp and r["source_checks"] == 128 and r["origin"] == origin and r["arm"] == slot
        return
    cut = 320 if seed < 8500 else 192
    slices = {"near":slice(cut-16,cut), "far":slice(cut-80,cut-64)}
    src, dst = slices[origin], slices[slot]
    perm = torch.arange(512,device="cuda")
    if origin != slot:
        perm[dst] = torch.arange(src.start,src.stop,device="cuda")
    assert perm[cut:].tolist() == list(range(cut,512))
    native = old.setup.GPT.forward
    checks = 0
    different_batches = 0

    def donor_attention(layer, args, ordinary):
        nonlocal checks, different_batches
        x, cos, sin = args
        mask = layer.experiment_mask
        assert x.shape[:2] == (8,512)
        for q in range(cut,cut+8):
            assert torch.where(mask[q,:cut])[0].tolist() == list(range(dst.start,dst.stop))
        routed = x.index_select(1,perm)
        assert torch.equal(routed[:,dst], x[:,src]) and torch.equal(routed[:,cut:], x[:,cut:])
        assert not torch.equal(cos[slices["near"]], cos[slices["far"]])
        assert not torch.equal(sin[slices["near"]], sin[slices["far"]])
        different_batches += int(not torch.equal(x[:,src], x[:,dst]))
        # Use the same positional cosines/sines and the native projection and attention math.
        alternate = layer.forward(routed, cos, sin)
        selected = slice(cut,cut+8)
        result = torch.cat((ordinary[:,:cut], alternate[:,selected], ordinary[:,cut+8:]),dim=1)
        assert torch.equal(result[:,:cut], ordinary[:,:cut]) and torch.equal(result[:,cut+8:], ordinary[:,cut+8:])
        if origin == slot:
            assert torch.equal(ordinary, alternate)
        checks += 1
        return result

    def forward(model, *args, **kwargs):
        first = model.blocks[0].attn
        if model.training and len(args)==2 and args[0].shape==(8,512) and first.experiment_mask[cut,dst.start].item():
            with first.register_forward_hook(donor_attention):
                return native(model,*args,**kwargs)
        return native(model,*args,**kwargs)

    # Stage outputs so only fully audited records are used on resume.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch)
        (tmp/"runs").mkdir()
        with patch.object(old, "HERE", tmp), patch.object(old.setup.GPT, "forward", forward):
            old.run(seed, slot, stamp)
        assert checks == 128 and different_batches == (128 if origin!=slot else 0)
        raw = old.design.read(tmp/"runs"/dest.name)
        raw.update(origin=origin, source_checks=checks, changed_batches=different_batches)
        old.setup.dump(tmp/"checked.json",raw)
        (tmp/"checked.json").replace(dest)


if __name__ == "__main__":
    stamp = max(old.setup.job.freeze(HERE/n) for n in ("PLAN.md","cross.py","score_cross.py"))
    old.design.configure()
    for seed in old.design.SEEDS:
        for origin,slot in CELLS:
            run(seed,origin,slot,stamp)
        print(seed,"verified",flush=True)
