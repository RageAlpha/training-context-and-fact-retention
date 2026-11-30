from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/"engine"
env=out/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for src in [base/"data",base/"benchmark",*(base/"env").glob("*.py")]:
    if src.name=="train.py":continue
    dst=(env if src.suffix==".py" else env.parent)/src.name
    if not dst.exists():dst.symlink_to(src)
s=(base/"env/train.py").read_text()
assert s.count('mode == "split" and omit == "boundary"')==1
s=s.replace('mode == "split" and omit == "boundary"','mode == "split" and omit == "none"')
assert s.count('(pos >= 264)')==1
(env/"train.py").write_text(s.replace('(pos >= 264)','(pos >= 256)'))
