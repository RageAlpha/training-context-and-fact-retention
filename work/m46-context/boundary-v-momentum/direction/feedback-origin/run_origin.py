"""Cross output residuals with downstream backward maps at the same model state."""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("matched_source_trial", HERE.parent/"matched-components/run_trial.py")
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)
from score_natural import measures

engine = matched.engine
native_forward = engine.setup.GPT.forward


class Origin(matched.MatchedSource):
    def __init__(self, cut, source, schedule):
        super().__init__(cut, source, schedule)
        self.saved_prob = None
        self.inputs = self.logits = None

    @contextmanager
    def installed(self):
        with super().installed():
            forward = engine.setup.GPT.forward
            def track(model, *args, **kwargs):
                if not (model.training and torch.is_grad_enabled() and len(args)==2 and args[0].shape==(8,512)):
                    return forward(model, *args, **kwargs)
                self.inputs = args
                def save_head(module, inputs, output):
                    self.logits = output
                hook = model.head.register_forward_hook(save_head)
                try:
                    return forward(model, *args, **kwargs)
                finally:
                    hook.remove()
                    self.inputs = self.logits = None
            with patch.object(engine.setup.GPT, "forward", track):
                yield

    def capture(self, model, loss):
        layer = model.blocks[0].attn
        p = layer.qkv.weight
        opened = not self.frames
        assert opened == bool(layer.experiment_mask[self.cut, self.cut-1])
        args, attention_output = self.tapped
        x, cos, sin = (a.detach() for a in args[:3])
        tokens, targets = self.inputs
        region = slice(self.cut, self.cut+8)
        logits = self.logits[:,region,:]
        gold = targets[:,region]
        prob = logits.detach().float().softmax(-1)
        opposite = engine.mask_at(self.cut, "split" if opened else "continuous", x.device)
        if opened:
            # Compute the other prediction before the trainer advances any parameters.
            self.paired_x = x.clone()
            with torch.no_grad(), patch.object(layer, "experiment_mask", opposite):
                closed_logits = native_forward(model, tokens)
                other = closed_logits[:,region,:].float().softmax(-1)
            self.saved_prob = (prob, other, gold.clone())
        else:
            reference_open, reference_closed, previous_gold = self.saved_prob
            assert torch.equal(x, self.paired_x) and torch.equal(gold, previous_gold)
            torch.testing.assert_close(prob,reference_closed,rtol=1e-5,atol=1e-7)
            other = reference_open
            self.paired_x = self.saved_prob = None

        def residual(probabilities):
            r = probabilities.clone()
            r.scatter_add_(2, gold.unsqueeze(-1), -torch.ones_like(r[:,:,:1]))
            return r/loss.numel()

        normal_grad, feedback = torch.autograd.grad(loss[:,region].sum()/loss.numel(), (p,attention_output),retain_graph=True)
        def backward(r):
            return torch.autograd.grad(logits,attention_output,grad_outputs=r.to(logits.dtype),retain_graph=True)[0]
        compare = backward(residual(prob))
        assert engine.base["rel_error"](compare,feedback)<.001
        swapped_feedback = backward(residual(other))
        with patch.object(layer,"experiment_mask",opposite):
            other_attention_output = layer(x,cos,sin)

        def weight_v(output, upstream):
            grad = torch.autograd.grad(output,p,upstream.detach(),retain_graph=True)[0]
            return grad.detach().reshape(3,p.shape[1],-1)[2]
        same = (normal_grad.detach().reshape(3,p.shape[1],-1)[2]+weight_v(other_attention_output,feedback))/2
        crossed = (weight_v(attention_output,swapped_feedback)+weight_v(other_attention_output,swapped_feedback))/2
        self.pending = p,torch.stack((same,crossed)),None

    @torch.no_grad()
    def patch(self, model, optimizer, saved):
        opened, closed = self.frames
        self.frames = []
        p = model.blocks[0].attn.qkv.weight
        v = p.reshape(3,p.shape[1],-1)[2]
        assert torch.equal(v,self.expected)
        moment = optimizer.state[p]["m"][2]
        rate = 1-optimizer.cfg.mom
        err = engine.base["rel_error"]
        full_error = err(rate*(opened[1]-closed[1]), saved[matched.parts.geo["NAME"]][1][2]-moment)
        so,sc = opened[2],closed[2]
        oo, oc = opened[0]/so
        cc, co = closed[0]/sc
        half = rate*(so+sc)/4
        prediction = half*((oo-oc)+(co-cc))
        propagation = half*((oo+oc)-(co+cc))
        clipping = rate*(so-sc)/2*(oo+cc)
        combined = prediction+propagation+clipping
        original = rate*(opened[0][0]-closed[0][0])
        closure = err(combined,original)
        selected = {"prediction":prediction,"propagation":propagation,"joint":combined}[self.source]
        prior = moment.clone()
        moment.add_(selected)
        applied_error = err(moment-prior,selected)
        assert max(full_error,closure,applied_error)<.001

        delta = v-self.reference
        size = delta.norm().item()
        target = self.schedule[len(self.history)]
        if not self.history:
            assert target==size==0
            actual,cosine = 0.,1.
        else:
            assert min(size,target)>0
            v.copy_(self.reference+delta*(target/size))
            change = v-self.reference
            actual = change.norm().item()
            cosine = ((delta*change).sum()/(size*actual)).item()
            assert abs(actual/target-1)<.001 and cosine>.9999
        self.history.append(dict(target=target,applied=actual,natural=size,cosine=cosine,
                                 full_error=full_error,closure=closure,applied_error=applied_error,
                                 clipping=clipping.norm().item(),original=original.norm().item()))
        return selected.norm().item()


def main():
    stamp = max(engine.setup.job.freeze(HERE/n) for n in ("PLAN.md","run_origin.py","score.py"))
    matched.design.configure()
    for seed in matched.design.SEEDS:
        cut = 320 if seed<8500 else 192
        base = matched.design.read(engine.name(seed,320,cut,-1))
        prior = matched.design.read(matched.path(seed,"error","error"))
        schedule = [r["applied"] for r in prior["trace"]]
        ids = np.flatnonzero(np.array(list(base["probes"]["0"]["per_fact_ok"]))=="1")
        sources = ("joint","prediction","propagation") if seed in (8401,8501) else ("prediction","propagation")
        for source in sources:
            dest = HERE/"runs"/f"{seed}-{source}.json"
            handle = Origin(cut,source,schedule)
            with patch.object(engine,"Region",lambda *_:handle), patch.object(engine,"name",lambda *_:dest), patch.dict(matched.parts.probe.opt.RULES,muon=handle.rule):
                raw = engine.run(seed,320,cut,0,128,stamp)
            assert raw["checkpoint"]==base["checkpoint"] and raw["batch_hashes"]==base["batch_hashes"]
            assert raw["probes"]["0"]==base["probes"]["0"]
            if source=="joint":
                gap = measures(raw,ids,128)-measures(prior,ids,128)
                assert abs(gap[0])<=.25 and abs(gap[1])<=.025,gap
        print(seed,"verified",flush=True)


if __name__=="__main__":
    main()
