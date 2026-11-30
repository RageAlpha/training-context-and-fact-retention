"""Apply a fixed alternative wording to held-out person-answer probes."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v-person-pairs"))
import measure
from pairs import PairTest, testing

ORIGINAL = (" was born in", " studied at", " majored in", " worked for", " has birth year")
REWORDED = ("'s birthplace was", " attended", "'s major was", "'s employer was", "'s year of birth was")


class RewordedPairs(PairTest):
    def __init__(self, world, flags):
        prompts = []
        self.samples = []
        for person in range(world.n_eval):
            entries = []
            for attr, (old_prompt, answer) in enumerate(world.prompt[person]):
                name = " " + world.names[person]
                assert world.tok.encode(name + ORIGINAL[attr]).ids == old_prompt
                new_prompt = world.tok.encode(name + REWORDED[attr]).ids
                assert new_prompt != old_prompt
                entries.append((new_prompt, answer))
            prompts.append(entries)
        super().__init__(SimpleNamespace(prompt=prompts, sep=world.sep), flags)
        for attr in range(5):
            group = np.flatnonzero(self.pairs[:, 0] % 5 == attr)
            if len(group):
                idx = group[0]
                left, right = self.pairs[idx] // 5
                lp, la = prompts[left][attr]
                rp, ra = prompts[right][attr]
                self.samples.append((idx, [(world.sep + p, a) for p, a in
                                           ((lp, la), (lp, ra), (rp, ra), (rp, la))]))

    def evaluate(self, model, reference_bits=None):
        full, divergence = super().evaluate(model)
        if self.samples:
            with testing(model):
                for idx, examples in self.samples:
                    for k, (prompt, answer) in enumerate(examples):
                        x = torch.tensor([prompt + answer[:-1]], device="cuda")
                        logits = model(x)
                        if isinstance(logits, tuple):
                            logits = logits[0]
                        probs = logits[0, len(prompt)-1:].float().log_softmax(-1)
                        total = probs[torch.arange(len(answer), device=x.device), answer].sum().item() / math.log(2)
                        np.testing.assert_allclose(total, full[idx, k], rtol=0, atol=.012)
            self.samples.clear()
        return full, divergence


if __name__ == "__main__":
    stamp = max(measure.setup.job.freeze(HERE / n) for n in ("PLAN.md", "measure_new.py", "compare.py"))
    measure.design.configure()
    build = measure.trainer_for_all_layers()
    with patch.object(measure, "HERE", HERE), patch.object(measure, "PairTest", RewordedPairs):
        for seed in measure.design.SEEDS:
            for arm in measure.ARMS:
                measure.run(seed, arm, build, stamp)
            print(seed, "verified", flush=True)
