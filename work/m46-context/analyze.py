"""Verify paired inputs/checkpoints, compute per-seed estimates, and plot all observations."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
records=[]
arms=[]
conditions = [(128,.008), (128,.032), (128,.0005), (128,.002), (192,.0005)]
for folder,width,seeds,factors in [(out,128,[11,22,33],[1,4]), (out/'followup',128,[44,55,66],[.0625,.25]), (out/'holdout',192,[77,88,99],[.0625])]:
    for seed in seeds:
        checkpoint=(folder/f'trunk-{seed}.pt')
        checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        group=[]
        for factor in factors:
            for window in (64,256):
                row=json.loads((folder/f'seed{seed}-lr{factor}-w{window}.jsonl').read_text())
                group.append(row)
                assert row['tokens']==512*4096 and row['steps']==512
                assert row['config']['d_model']==width and row['params']=={128:754560,192:1500480}[width] and row['config']['fseed']==seed
                assert row['config']['glrx']==factor and row['window']==window
                assert row['config']['gckpt']==str(checkpoint) and set(row['probes'])=={'0','8','32','64','128'}
                start=row['probes']['0']; learned=np.array(list(start['per_fact_ok']))=='1'
                assert len(learned)==320 and learned.any()
                def bits(probe):
                    return mean(probe['bits_by_k'][k] for k in ('64','128'))
                for t,probe in row['probes'].items():
                    final=np.array(list(probe['per_fact_ok']))=='1'
                    survivors=int(np.sum(learned & final))
                    records.append(dict(width=width,seed=seed,lr=.008*factor,window=window,step=int(t),
                                learned=int(learned.sum()),still_correct=survivors,
                                retention_pct=100*survivors/learned.sum(),
                                high_repeat_bits_increase=bits(probe)-bits(start),
                                final_validation_loss=row['val_loss']))
                arms.append(dict(width=width,tag=row['tag'],trunk_sha256=checkpoint_hash,batch_sha256=row['phase2_hash'],
                                 max_gpu_allocated_mib=row['gpu_peak_mb'],params=row['params']))
        assert len({row['phase2_hash'] for row in group})==1
        assert all(row['probes']['0']==group[0]['probes']['0'] for row in group)
assert len({a['batch_sha256'] for a in arms})==9
def export(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
export('observations.csv',records)
export('controls.csv',arms)
effects=[]
for width,lr in conditions:
    for seed in sorted({x['seed'] for x in records if x['lr']==lr and x['width']==width}):
        short,long=sorted((x for x in records if (x['lr'],x['seed'],x['step'])==(lr,seed,128)),key=lambda x:x['window'])
        effects.append(dict(width=width,lr=lr,seed=seed,learned=short['learned'],
                        short_correct=short['still_correct'],long_correct=long['still_correct'],
                        short_pct=short['retention_pct'],long_pct=long['retention_pct'],
                        delta_pp=long['retention_pct']-short['retention_pct'],
                        delta_high_repeat_bits=long['high_repeat_bits_increase']-short['high_repeat_bits_increase'],
                        delta_validation_loss=long['final_validation_loss']-short['final_validation_loss']))
export('paired-endpoints.csv',effects)
summary=[]
for width,lr in conditions:
    rows=[e for e in effects if e['lr']==lr and e['width']==width]
    summary.append(dict(width=width,lr=lr,**{k:round(mean(x[k] for x in rows),4) for k in
                   ('short_pct','long_pct','delta_pp','delta_high_repeat_bits','delta_validation_loss')},
                   individual_delta_pp=[round(x['delta_pp'],3) for x in rows]))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
holdout = [e for e in effects if e['width']==192]
check = {'primary_prediction_met': bool(mean(e['delta_pp'] for e in holdout)>0 and sum(e['delta_pp']>0 for e in holdout)>=2),
         'n_positive': int(sum(e['delta_pp']>0 for e in holdout)), 'n_pairs':len(holdout),
         'mean_delta_pp':mean(e['delta_pp'] for e in holdout), 'secondary_prediction_met':mean(e['delta_high_repeat_bits'] for e in holdout)<0}
(out/'holdout'/'check.json').write_text(json.dumps(check,indent=2))
fig, axes=plt.subplots(2,3,sharex=True,sharey=True,figsize=(11.5,6))
axes.flat[5].set_visible(False)
for ax,(width,lr) in zip(axes.flat,conditions):
    for w,color in [(64,'#246986'),(256,'#be582f')]:
        times=[0,8,32,64,128]
        dots=np.array([[p['retention_pct'] for p in records if p['width']==width and p['window']==w and p['lr']==lr and p['step']==t] for t in times])
        ax.plot(times,dots,alpha=.23,color=color,linewidth=.9)
        ax.plot(times,dots.mean(1),marker='o',ms=3,color=color,label=f'{w} tokens per layer')
    ax.set_title(('Holdout' if width==192 else 'Pilot' if lr>=.008 else 'Follow-up')+f' | width {width} | LR {lr:g}')
    ax.grid(alpha=.18)
axes[0,0].legend(fontsize=8)
fig.supxlabel('Updates after fact exposure')
fig.supylabel('Initially recalled facts still correct (%)')
fig.tight_layout()
fig.savefig(out/'retention.png',dpi=170)
print(json.dumps(summary,indent=2))
