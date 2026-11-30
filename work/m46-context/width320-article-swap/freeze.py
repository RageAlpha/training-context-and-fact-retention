from datetime import datetime,timezone
import hashlib
import json
import sys
from types import SimpleNamespace
from paths import OUT, TOP, NEW, PAIRS, KS, diagonal, tag, read

sys.path.insert(0,str(TOP/"residual-positions"))
from stats import score
sys.path.insert(0,str(TOP.parents[1]/"fit"))
import prereg
assert not (OUT/"predictions.jsonl").exists() and not (OUT/"runs").exists()
fit=NEW/"fit.json"
assert hashlib.sha256(fit.read_bytes()).hexdigest()=="f436627636271a58e122d05e329ef6af036c3373df773295c037fe1b14687b4b"
jobs=[]
for a,b in PAIRS:
    gain={s:score(read(diagonal(s,256)))[0]-score(read(diagonal(s,0)))[0] for s in (a,b)}
    for m,d in ((a,b),(b,a)):
        for k in KS:
            jobs.append(dict(tag=tag(m,d,k),model_seed=m,article_seed=d,k=k,width=320,
                             gain_from_model=gain[m],gain_from_articles=gain[d]))
(OUT/"jobs.jsonl").write_text("".join(json.dumps(j)+"\n" for j in jobs))
prereg.virtual_row=lambda j,defaults,data:dict(width=j["width"],k=j["k"])
prereg.cmd_write(SimpleNamespace(fit=str(fit),jobs=str(OUT/"jobs.jsonl"),out=str(OUT/"predictions.jsonl"),
                                results=str(OUT/"results.jsonl"),defaults="{}",data=""))
now=datetime.now(timezone.utc).isoformat(timespec="seconds")
with (TOP/"FREEZE.md").open("a") as f:
    for name in ("predictions.jsonl","jobs.jsonl","PLAN.md"):
        path=OUT/name
        f.write(f"{now} {hashlib.sha256(path.read_bytes()).hexdigest()} {path.relative_to(TOP)}\n")
        path.chmod(0o444)
