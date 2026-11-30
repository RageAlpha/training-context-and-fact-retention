import json
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
out=Path(__file__).resolve().parent
improvements={}
for seed in (201,202):
    for lr in (.0005,.001,.002):
        for w in (64,256):
            p=out/"pilot"/str(lr)/f"seed{seed}-w{w}.jsonl"
            scores=json.loads(p.read_text(),parse_float=Decimal)["probes"]
            improvements[seed,lr,w]=scores["0"]["web"]-scores["128"]["web"]
def floor(x):
    return x.quantize(Decimal(".01"),rounding=ROUND_FLOOR)
primary=floor(Decimal(".9")*min(improvements.values()))
secondary=floor(primary/2)
assert 0<secondary<primary
target=dict(primary=float(primary),secondary=float(secondary),pilot_end_improvements={str(k):float(v) for k,v in improvements.items()})
dst=out/"targets.json"
if dst.exists(): assert json.loads(dst.read_text())==target
else: dst.write_text(json.dumps(target,indent=2)+"\n")
print(primary,secondary,min(improvements.values()),max(improvements.values()))
