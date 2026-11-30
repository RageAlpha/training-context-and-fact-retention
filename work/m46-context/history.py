"""Reproduce repository analyses from the public run table without loading unrelated searches."""
from pathlib import Path
import json, gzip, subprocess, sys
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
from tools import claims_fits, claims_data
frozen={r['tag'] for r in claims_data.read_jsonl(str(root/'problems/forgetting/data/llm.jsonl.gz'))}
rows=[]
total=0
with gzip.open(out/'runs.jsonl.gz','rt') as src:
    for line in src:
        r=json.loads(line)
        total+=1
        if r.get('protocol')=='lf' and r.get('kept') and r.get('lr'):
            row=claims_data.derived(r)
            row['in_frozen']=int(r['tag'] in frozen)
            rows.append(row)
claims_fits.rows=lambda name='lf.jsonl':rows
print('Downloaded rows',total,'eligible curves',len(rows))
sys.argv=['claims_fits.py','pairs','seq']
claims_fits.pairs()
claims_fits.batchseq()
