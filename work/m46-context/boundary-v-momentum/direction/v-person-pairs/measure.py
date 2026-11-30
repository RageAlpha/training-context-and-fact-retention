"""Replay each original V intervention with the same reciprocal-answer probe."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
for folder in ("v-reverse", "v-recovery", "person-answer"):
    sys.path.insert(0, str(BASE / folder))
import run_recovery
import run_reverse
from pairs import PairTest
from run_recovery import design, measures, setup, trainer_for_all_layers

STEPS = list(range(0, 129, 8))
ARMS = ("cut", "v", "open", "reverse")


def run(seed, arm, build, stamp):
    cut = 320 if seed < 8500 else 192
    folder = HERE / "runs"
    dest = folder / f"{seed}-{arm}.json"
    array_file = dest.with_suffix(".npz")
    if dest.exists():
        assert array_file.exists() and design.read(dest)["started"] > stamp
        return
    reverse = arm == "reverse"
    source = run_reverse if reverse else run_recovery
    baseline = design.read(source.HERE / "runs" / dest.name)
    expected = baseline["probes"]["0"]
    evaluate = setup.FactWorld.evaluate
    test = None
    values = {}

    def record(world, model, device, at):
        nonlocal test
        stats = evaluate(world, model, device, at)
        step = at - world.w1
        if step in STEPS and step not in values:
            if test is None:
                assert step == 0 and stats["per_fact_ok"] == expected["per_fact_ok"]
                test = PairTest(world, expected["per_fact_ok"])
            values[step] = test.evaluate(model, stats["per_fact_bits"])
        return stats

    # The unmodified training runners check masks, token hashes and swaps internally.
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch)
        (tmp / "runs").mkdir()
        with patch.object(source, "HERE", tmp), patch.object(setup.FactWorld, "evaluate", record):
            if reverse:
                source.run(seed, build, stamp)
            else:
                source.run(seed, cut, arm, stamp, build)
        raw = design.read(tmp / "runs" / dest.name)
        for key in ("seed", "cut", "arm", "forwards", "steps", "batch_hashes", "checkpoint"):
            assert raw[key] == baseline[key]
        assert len(raw["swaps"]) == len(baseline["swaps"])
        assert raw["probes"]["0"] == expected and list(values) == STEPS
        ids = np.flatnonzero(np.array(list(expected["per_fact_ok"])) == "1")
        delta = measures(raw, ids, 128) - measures(baseline, ids, 128)
        assert abs(delta[0]) <= .25 and abs(delta[1]) <= .025, (seed, arm, delta)
        np.savez_compressed(tmp / "pairs.npz", pairs=test.pairs, steps=STEPS,
                            full=np.stack([values[s][0] for s in STEPS]),
                            divergence=np.stack([values[s][1] for s in STEPS]))
        (tmp / "pairs.npz").replace(array_file)
        raw.update(replay_delta=delta.tolist(), eligible=len(test.own), pairs=len(test.pairs))
        setup.dump(tmp / "complete.json", raw)
        (tmp / "complete.json").replace(dest)


if __name__ == "__main__":
    stamp = max(setup.job.freeze(HERE / name) for name in ("PLAN.md", "measure.py", "score_v_pairs.py"))
    design.configure()
    build = trainer_for_all_layers()
    for seed in design.SEEDS:
        for arm in ARMS:
            run(seed, arm, build, stamp)
        print(seed, "four verified arms", flush=True)
