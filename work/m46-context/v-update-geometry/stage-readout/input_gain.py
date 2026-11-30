from pathlib import Path
import math
import runpy
import torch

DIR = Path(__file__).resolve().parent
stage = runpy.run_path(str(DIR / "run_stages.py"))
geo, setup, ex, ps, opt, Intervention = (stage[k] for k in ("geo","setup","ex","ps","opt","Intervention"))
OUT = DIR / "input"
OUT.mkdir(exist_ok=True)


def probe_factory(seed):
    @torch.no_grad()
    def probe(model, p, displacement, items):
        x, y, z = items
        valid = (y >= 0).flip([1]).cumsum(1).flip([1]) > 0
        w = p.shape[1]
        weights = p.view(3,w,w)[2]
        # The first block receives token embeddings before its first RMSNorm.
        inputs = model.blocks[0].n1(model.emb(x)).float()
        X = (inputs * (valid * z[:,None]).sqrt().unsqueeze(-1)).reshape(-1,w).double()
        covariance = X.T @ X
        matrices = [weights.double(), displacement.double()]
        def gain(gram):
            squared = (gram*covariance).sum()
            return (w*squared/(gram.trace()*covariance.trace())).sqrt().item()
        grams = [m.T @ m for m in matrices]
        gw, gd = map(gain, grams)
        predicted = .001*gd/gw
        # Explicit matrix multiplication, including the same pre-registered weight dose.
        observed = .001*(weights.norm()/displacement.norm()).item()*(
            (X @ matrices[1].T).norm()/(X @ matrices[0].T).norm()).item()
        assert abs(observed-predicted) < 2e-8
        generator=torch.Generator(device="cpu").manual_seed(677053+1000*seed+w)
        random_gains=[]
        for _ in range(8):
            perm=torch.randperm(w,generator=generator).cuda()
            signs=(2*torch.randint(2,(w,),generator=generator)-1).cuda().double()
            altered=[gain(g[perm[:,None],perm[None,:]]*signs[:,None]*signs[None,:]) for g in grams]
            random_gains.append(altered)
        return dict(gw=gw,gd=gd,predicted=predicted,shuffles=random_gains)
    return probe

def path(w,s,d,a):
    return OUT/f"{s}-{w}.json"

def main():
    stamp=max(setup.job.freeze(DIR/n) for n in ("INPUT-PLAN.md","input_gain.py"))
    ex.path=path
    ex.instrument_margins()
    for s in geo["CASES"]:
        for w in setup.WIDTHS:
            d=geo["DOSES"][str(w)]
            trace=OUT/f"{s}-{w}-gain.json"
            if not trace.exists():
                handle=Intervention(w,s,"control",None)
                Intervention.patch.__wrapped__.__globals__["probe"]=probe_factory(s)
                ex.splice=lambda a:handle.patch
                opt.RULES["muon"]=handle.rule
                try:
                    ex.run(w,s,d,"control")
                finally:
                    opt.RULES["muon"]=geo["RULE"]
                setup.dump(trace,[r for r in handle.rows if "probe" in r])
            r=setup.job.load(path(w,s,d,"control"))
            ref=setup.job.load(ps.new_result(w,s,d,"none"))
            assert r["started"]>stamp and r["probes"]["0"]==ref["probes"]["0"]
            assert all(r[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
            assert len(setup.job.load(trace))==8
        print(s,"verified",flush=True)

if __name__=="__main__":
    main()
