from pathlib import Path
import json,csv
from statistics import mean
from collections import defaultdict
import gzip
root=Path(__file__).resolve().parent
fields=('width','layers','heads','hidden','batch','steps','sched','peak','mlr','wd','min_lr_frac','warmup','decay','window','momentum','opt')
groups=defaultdict(lambda:defaultdict(list))
with gzip.open(root/'runs.jsonl.gz','rt') as f:
    for line in f:
        r=json.loads(line)
        if r.get('protocol')=='lf' and r.get('kept') and r.get('sched') in ('cos','wsd','const') and r.get('momentum')==0.95 and r.get('seq') in (64,1024):
            groups[tuple(r.get(k) for k in fields)][r['seq']].append(r['kept'][-1])
pairs=[]
for key,sizes in groups.items():
    if len(sizes)==2:
        a,b=mean(sizes[64]),mean(sizes[1024])
        pairs.append(dict(zip(fields,key),kept64=a,kept1024=b,difference=b-a))
if pairs:
    with (root/'historical-64-1024.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
print('strict 64/1024 matched cells',len(pairs))
for peak in sorted({p['peak'] for p in pairs}):
    cells=[p for p in pairs if p['peak']==peak]
    print(peak,len(cells),round(mean(p['difference'] for p in cells),5))
