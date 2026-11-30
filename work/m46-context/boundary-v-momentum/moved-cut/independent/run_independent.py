"""Prepare a separate document stream and apply the unchanged moved-cut intervention."""
import argparse
import csv
import hashlib
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_moved_v2 as engine
from design import CONTROL, PREVIOUS, measures, read, output_csv

TOP = PREVIOUS.parent
POOL = TOP / "fresh-layer-reading/reading-corpus"
INITIAL_POOL = engine.ps.POOL
SEEDS = range(7301,7309)
OFFSETS = (0,8,24,64)
WIDTH = 320
CUT = 320

def schedules():
    with (INITIAL_POOL/"documents.csv").open() as f:
        exclude = {r["sha256"] for r in csv.DictReader(f)}
    with (POOL/"documents.csv").open() as f:
        available = {r["sha256"]:r for r in csv.DictReader(f) if int(r["tokens"]) >= 513 and r["sha256"] not in exclude}
    rows = list(available.values())
    rng = np.random.default_rng(7301320)
    groups = np.array_split(rng.permutation(len(rows)), len(SEEDS))
    manifest = []
    for s,group in zip(SEEDS,groups):
        picks = rng.choice(group,size=1024,replace=True)
        chosen = [rows[i] for i in picks]
        starts = np.array([rng.integers(int(r["offset"])+1,int(r["offset"])+int(r["tokens"])-511) for r in chosen]).reshape(128,8)
        path = HERE/f"starts-{s-1100}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path), starts)
        else:
            np.save(path,starts)
        used = {r["sha256"] for r in chosen}
        assert used.isdisjoint(exclude)
        manifest.append(dict(seed=s,documents=len(used),batches=128,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return manifest

def prepare():
    manifest = schedules()
    schedule_file = HERE/"schedules.csv"
    if not schedule_file.exists():
        output_csv(schedule_file,manifest)
    else:
        with schedule_file.open() as f:
            assert list(csv.DictReader(f)) == [{k:str(v) for k,v in row.items()} for row in manifest]
    calibration = {d:[] for d in (0,64)}
    for s in range(6201,6209):
        ctrl=read(CONTROL/f"{s}-320-none.json")
        ids=np.flatnonzero(np.array(list(ctrl["probes"]["0"]["per_fact_ok"]))=="1")
        for d,a in ((0,"front8"),(64,"later8")):
            raw=read(PREVIOUS/f"{s}-320-{a}.json")
            calibration[d].append((measures(raw,ids,128)-measures(ctrl,ids,128))[0])
    near,far = [np.mean(calibration[d]) for d in (0,64)]
    rows=[]
    for s in SEEDS:
        for d in OFFSETS:
            rows.append(dict(seed=s,offset=d,near=near,far=far,relative=far+(near-far)*2**(-d/8),
                        two_groups=near if d==0 else far,absolute=far+(near-far)*2**(-abs(CUT+d-256)/8),
                        constant=(near+far)/2,zero=0))
    path=HERE/"predictions.csv"
    if not path.exists():
        assert not list((HERE/"runs").glob("*.json"))
        output_csv(path,rows)
    else:
        with path.open() as f:
            assert list(csv.DictReader(f)) == [{k:str(v) for k,v in row.items()} for row in rows]
    return max(engine.setup.job.freeze(HERE/n) for n in ("PLAN.md","schedules.csv","predictions.csv","run_independent.py"))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    stamp=prepare()
    if args.prepare:
        return
    (HERE/"runs").mkdir(exist_ok=True)
    geometry=TOP/"v-update-geometry"
    sys.path.insert(0,str(geometry))
    acquire=runpy.run_path(str(geometry/"arch.py"))["trunk"]
    acquire.__globals__["DIR"]=HERE
    engine.CONTROL=HERE
    engine.name=lambda s,w,b,d: HERE/"runs"/f"{s}-{w}-b{b}-d{d}.json"
    engine.ps.DIR,engine.ps.POOL=HERE,POOL
    engine.expected.cache_clear()
    for s in SEEDS:
        ref=acquire(WIDTH,s)
        assert ref["config"]["fseed"]==ref["config"]["seed"]==s
        assert (ref["config"]["n_layers"],ref["config"]["n_heads"],ref["config"]["dense_hidden"])==(3,8,640)
        for d in (-1,*OFFSETS):
            engine.run(s,WIDTH,CUT,d,128,stamp)
        print(s,"fresh checkpoint and five trajectories verified",flush=True)

if __name__=="__main__":
    main()
