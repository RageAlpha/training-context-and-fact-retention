import hashlib
import json
import sys
from pathlib import Path
from tokenizers import Tokenizer
folder = Path(__file__).resolve().parent
engine = folder.parent / "engine"
sys.path.insert(0, str(engine / "env"))
from facts import FactWorld

tokenizer = Tokenizer.from_file(str(engine/"data/fineweb_v1024/tokenizer.json"))
rows = []
for seed in range(101,107):
    world = FactWorld(tokenizer,64,[1,2,4,8,16,32,64,128],512,seed=seed,win=(.25,.75))
    inputs = [world.sep + p + v for person in world.prompt for p,v in person]
    rows.append(dict(seed=seed, n=len(inputs), max_scored_input_length=max(len(x)-1 for x in inputs),
                     questions_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest()))
assert all(r["n"]==320 and r["max_scored_input_length"]<=64 for r in rows)
(folder/"question-check.json").write_text(json.dumps(rows,indent=2)+"\n")
print(rows)
