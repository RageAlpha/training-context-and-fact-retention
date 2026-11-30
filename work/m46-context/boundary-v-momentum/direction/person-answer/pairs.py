"""Balanced same-attribute identity swaps, with full-answer and first-divergence scores."""
from contextlib import contextmanager
from itertools import combinations
import math

import numpy as np
import torch


@contextmanager
def testing(model):
    training = model.training
    model.eval()
    try:
        assert all(getattr(b.attn,"experiment_mask",None) is None for b in model.blocks)
        with torch.no_grad():
            yield
    finally:
        model.train(training)


class PairTest:
    def __init__(self, world, flags):
        items = {}
        for fact, flag in enumerate(flags):
            if flag=="1":
                person, attr = divmod(fact,5)
                prompt, answer = world.prompt[person][attr]
                items[fact] = (tuple(world.sep+prompt),tuple(answer))
        bank = {}
        examples = []
        own = {}
        def example(fact, answer):
            key = (fact,answer)
            if key not in bank:
                bank[key] = len(examples)
                examples.append((items[fact][0],answer))
            return bank[key]
        pairs, quartet, divergence = [], [], []
        for i,j in combinations(items,2):
            pi,a = items[i]
            pj,b = items[j]
            if i%5!=j%5 or a==b or len(a)!=len(b):
                continue
            assert i//5!=j//5 and pi!=pj
            oa, ab, ob, ba = example(i,a),example(i,b),example(j,b),example(j,a)
            own[i],own[j] = oa,ob
            pairs.append((i,j))
            quartet.append((oa,ab,ob,ba))
            divergence.append(next(k for k,(v,w) in enumerate(zip(a,b)) if v!=w))
        assert pairs
        self.pairs=np.array(pairs)
        self.quartet=np.array(quartet)
        self.div=np.array(divergence)
        self.own=own
        self.batches=[]
        self.max_answer=max(len(a) for _,a in examples)
        for start in range(0,len(examples),128):
            batch=examples[start:start+128]
            n=len(batch)
            steps=max(len(p)+len(a)-1 for p,a in batch)
            x=torch.zeros(n,steps,dtype=torch.long)
            positions=torch.zeros(n,self.max_answer,dtype=torch.long)
            ids=torch.zeros_like(positions)
            mask=torch.zeros_like(positions,dtype=torch.bool)
            for row,(p,a) in enumerate(batch):
                seq=p+a
                x[row,:len(seq)-1]=torch.tensor(seq[:-1])
                positions[row,:len(a)]=torch.arange(len(p)-1,len(seq)-1)
                ids[row,:len(a)]=torch.tensor(a)
                mask[row,:len(a)]=True
            self.batches.append(tuple(v.cuda() for v in (x,positions,ids,mask)))

    def evaluate(self,model,reference_bits=None):
        data=[]
        with testing(model):
            for x,positions,ids,mask in self.batches:
                logits=model(x)
                if isinstance(logits,tuple):
                    logits=logits[0]
                at=logits[torch.arange(len(x),device=x.device)[:,None],positions]
                logp=at.float().log_softmax(-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1)
                data.append((logp.masked_fill(~mask,0)/math.log(2)).cpu().numpy())
        tokens=np.concatenate(data)
        scores=tokens.sum(1,dtype=np.float64)
        if reference_bits is not None:
            assert max(abs(scores[k]+reference_bits[i]) for i,k in self.own.items())<.006
        four=scores[self.quartet]
        divergent=tokens[self.quartet,self.div[:,None]].astype(np.float64)
        return four,divergent


def summarize(four,divergent):
    first=four[:,0]-four[:,1]
    second=four[:,2]-four[:,3]
    return dict(binding=float(((first+second)/2).mean()),
                double_correct=float(100*((first>0)&(second>0)).mean()),
                gold=float(four[:,[0,2]].mean()),swapped=float(four[:,[1,3]].mean()),
                divergence=float(((divergent[:,0]-divergent[:,1]+divergent[:,2]-divergent[:,3])/2).mean()))
