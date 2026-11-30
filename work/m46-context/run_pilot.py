"""Run the locked paired experiment sequentially, resuming complete arms from per-arm files."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
out=Path(__file__).resolve().parent
engine=out/'engine/env/train.py'
followup=sys.argv[1:]==['--followup']
holdout=sys.argv[1:]==['--holdout']
assert not sys.argv[1:] or followup or holdout
if followup:
    out=out/'followup'
    out.mkdir(exist_ok=True)
seeds=(44,55,66) if followup else (11,22,33)
factors=(0.0625,0.25) if followup else (1,4)
if holdout:
    out=out/'holdout'
    seeds=(77,88,99)
    factors=(0.0625,)
for seed in seeds:
    for factor in factors:
        for window in (64,256):
            tag=f'seed{seed}-lr{factor}-w{window}'
            dest=out/(tag+'.jsonl')
            if dest.exists():
                row=json.loads(dest.read_text())
                assert row['steps']==512 and row['window']==window and '128' in row['probes']
                continue
            tmp=out/(tag+'.partial')
            if tmp.exists():
                raise RuntimeError(f'Inspect incomplete output {tmp}')
            settings=dict(vocab=1024,d_model=128,n_layers=3,n_heads=4,dense_hidden=256,
                          seed=seed,fseed=seed,seq_len=256,batch=16,lr=0.008,mlr=0.008,
                          glrx=factor,opt='muon',sched='const',warmup=20,facts=64,fkmax=128,
                          fwlo=0.25,fwhi=0.75,freq_eval=0,clip=1.0,mwd=0,
                          gckpt=str(out/f'trunk-{seed}.pt'))
            if holdout:
                settings.update(d_model=192,n_heads=6,dense_hidden=384)
            args=[sys.executable,'-I',str(engine),'--method','dense',
                  '--device','cuda','--data','fineweb_v1024','--steps','512','--threads','2',
                  '--eval_seqs','64','--tag',tag,'--out',str(tmp),'--set',
                  *(f'{k}={v}' for k,v in settings.items())]
            with (out/(tag+'.log')).open('w') as log:
                subprocess.run(args,env={**os.environ,'M46_WINDOW':str(window)},stdout=log,stderr=subprocess.STDOUT,check=True)
            row=json.loads(tmp.read_text())
            assert len(row['probes'])==5 and row['steps']==512
            tmp.replace(dest)
            print(tag,'complete',row['train_seconds'],flush=True)
