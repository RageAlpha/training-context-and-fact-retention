"""Adapt only model size and artifact location for the paired-width replication."""
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent
for name in ("run.py","analyze.py","audit_history.py"):
    s=(base/name).read_text()
    if name=="run.py":
        s=s.replace("d_model=128,n_layers=3,n_heads=4,dense_hidden=256","d_model=192,n_layers=3,n_heads=6,dense_hidden=384")
        s=s.replace('out/f"engine{acq}/env/train.py"','out.parent/f"engine{acq}/env/train.py"')
        s=s.replace('assert r.get("acquisition_window",256)==acq', 'assert r["params"]==1500480 and r.get("acquisition_window",256)==acq')
        if "d_model=192" not in s: raise ValueError("Unexpected runner source")
    elif name=="analyze.py":
        s=s.replace("512*4096,754560,a,w","512*4096,1500480,a,w")
        s=s.replace("def analyze(prior):","def analyze(prior):\n    assert not prior, 'The small-model results reside in the parent directory'")
    dest=out/name
    if dest.exists(): assert dest.read_text()==s
    else: dest.write_text(s)
