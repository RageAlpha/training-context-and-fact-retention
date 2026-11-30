"""Generate the two fixed-schedule trainers from the original validated versions."""
from pathlib import Path
out=Path(__file__).resolve().parent
for acquisition in (64,256):
    src=out.parent/("matched-low-lr/acquisition/engine" if acquisition==64 else "engine")
    env=out/f"engine{acquisition}/env"
    env.mkdir(parents=True,exist_ok=True)
    for p in (src/"data",src/"benchmark",*(src/"env").glob("*.py")):
        if p.name=="train.py": continue
        dest=(env if p.suffix==".py" else env.parent)/p.name
        if not dest.exists(): dest.symlink_to(p)
    text=(src/"env/train.py").read_text()
    condition="        if step + 1 - fw.w1 in (8, 32, 64, 128):"
    assert text.count(condition)==1
    text=text.replace(condition,"        if step + 1 > fw.w1 and (step + 1 - fw.w1) % 8 == 0:")
    (env/"train.py").write_text(text)
