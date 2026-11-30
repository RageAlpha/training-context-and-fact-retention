"""Replay three verified trajectories, measuring answers under reciprocal name swaps."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from pairs import PairTest, summarize

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"feedback-origin"))
import run_origin as origin
engine=origin.engine
design=origin.matched.design


class Observations:
    def __init__(self,seed,baseline):
        self.seed=seed
        self.flags=baseline["probes"]["0"]["per_fact_ok"]
        self.test=None
        self.curves={}
        self.full={}
        self.div={}
        self.direct={}

    def observe(self,world,model,step,stats):
        if step not in range(0,129,8) or step in self.curves:
            return
        if self.test is None:
            assert step==0 and stats["per_fact_ok"]==self.flags
            self.test=PairTest(world,self.flags)
        a,b=self.test.evaluate(model,stats["per_fact_bits"])
        self.curves[step]=summarize(a,b)
        self.full[step],self.div[step]=a,b

    @torch.no_grad()
    def local(self,model,reference,step):
        p=model.blocks[0].attn.qkv.weight
        v=p.reshape(3,p.shape[1],-1)[2]
        actual=v.clone()
        try:
            active=summarize(*self.test.evaluate(model))
            v.copy_(reference)
            without=summarize(*self.test.evaluate(model))
        finally:
            v.copy_(actual)
        assert torch.equal(v,actual)
        self.direct[step]={k:active[k]-without[k] for k in active}


class MeasuredDirection(origin.Origin):
    def __init__(self,cut,arm,schedule,observations):
        super().__init__(cut,arm,schedule)
        self.observations=observations

    def patch(self,model,optimizer,saved):
        value=super().patch(model,optimizer,saved)
        step=len(self.history)
        if step in (16,32,64,96,128):
            self.observations.local(model,self.reference,step)
        return value


def run(seed,cut,arm,stamp):
    base=design.read(design.HERE/"runs"/f"{seed}-320-b{cut}-d-1.json")
    out=HERE/"runs"
    dest=out/f"{seed}-{arm}.json"
    measurements=out/f"{seed}-{arm}-pairs.json"
    archive=out/f"{seed}-{arm}.npz"
    if measurements.exists():
        assert dest.exists() and archive.exists()
        return
    # An interrupted replay only becomes usable when all pair observations exist.
    import time
    temp=out/f"{seed}-{arm}-replay-{time.time_ns()}.json"
    obs=Observations(seed,base)
    evaluate=engine.setup.FactWorld.evaluate
    def observed(world,model,device,at):
        result=evaluate(world,model,device,at)
        obs.observe(world,model,at-world.w1,result)
        return result
    previous=design.read(origin.matched.path(seed,"error","error"))
    schedule=[r["applied"] for r in previous["trace"]]
    handle=MeasuredDirection(cut,arm,schedule,obs)
    offset=-1 if arm=="control" else 0
    with patch.object(engine.setup.FactWorld,"evaluate",observed),patch.object(engine,"Region",lambda *_:handle),patch.object(engine,"name",lambda *_:temp),patch.dict(origin.matched.parts.probe.opt.RULES,muon=origin.matched.parts.native if arm=="control" else handle.rule):
        raw=engine.run(seed,320,cut,offset,128,stamp)
    reference=base if arm=="control" else previous if arm=="joint" else design.read(origin.HERE/"runs"/f"{seed}-prediction.json")
    ids=np.flatnonzero(np.array(list(obs.flags))=="1")
    diff=origin.measures(raw,ids,128)-origin.measures(reference,ids,128)
    assert raw["checkpoint"]==base["checkpoint"] and raw["batch_hashes"]==base["batch_hashes"]
    assert abs(diff[0])<=.25 and abs(diff[1])<=.025 and raw["probes"]["0"]==base["probes"]["0"]
    steps=list(range(0,129,8))
    assert sorted(obs.curves)==steps and len(obs.direct)==(0 if offset<0 else 5)
    np.savez_compressed(archive,pairs=obs.test.pairs,steps=steps,full=np.stack([obs.full[i] for i in steps]),
                        divergence=np.stack([obs.div[i] for i in steps]))
    temp.replace(dest)
    engine.setup.dump(measurements,dict(seed=seed,cut=cut,arm=arm,pairs=len(obs.test.pairs),facts=len(obs.test.own),
                                       initial=len(ids),curves=obs.curves,direct=obs.direct,replay_delta=diff.tolist()))


def main():
    stamp=max(engine.setup.job.freeze(HERE/n) for n in ("PLAN.md","pairs.py","run_pairs.py","score.py"))
    design.configure()
    for seed in design.SEEDS:
        for arm in ("control","prediction","joint"):
            run(seed,320 if seed<8500 else 192,arm,stamp)
        print(seed,"verified",flush=True)


if __name__=="__main__":
    main()
