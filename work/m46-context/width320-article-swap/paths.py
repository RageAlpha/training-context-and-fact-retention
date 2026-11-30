from pathlib import Path
import json

OUT=Path(__file__).resolve().parent
TOP=OUT.parent
OLD=TOP/"width256-320/320"
NEW=TOP/"prospective-320-first8"
EXT=TOP/"prospective-320-four-conditions"
PAIRS=list(zip(range(611,619),range(1901,1909)))
KS=(0,256)

def read(p):
    return json.loads(p.read_text())

def diagonal(s,k):
    if s<1900:
        return OLD/"runs"/("split-none" if k==0 else "continuous-none")/f"{s}.json"
    return (NEW if k==0 else EXT)/"runs"/f"m46-prospective-w320-s{s}-k{k}.json"

def trunk(s):
    return (OLD if s<1900 else NEW)/"trunks"/f"{s}.json"

def schedule(s):
    return (TOP/"residual-positions" if s<1900 else NEW)/"starts"/f"{s}.npy"

def tag(m,d,k):
    return f"m46-swap-m{m}-d{d}-k{k}"

def branch(m,d,k):
    if m==d:
        return diagonal(m,k)
    return OUT/"runs"/(tag(m,d,k)+".json")
