from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
TOP=ROOT.parent
sources={"acquire": TOP/"fixed-exposure-windows/engine256",
         "read": TOP/"residual-positions/full-targets/engine"}
for label,source in sources.items():
    env=ROOT/label/"env"
    env.mkdir(parents=True,exist_ok=True)
    for src in (source/"data",source/"benchmark",*(source/"env").glob("*.py")):
        dest=(env if src.suffix==".py" else env.parent)/src.name
        if src.name=="train.py":
            shutil.copyfile(src,dest)
        elif src.name=="facts.py":
            txt=src.read_text()
            marker='def _words(rng, n, used):'
            assert txt.count(marker)==1
            dest.write_text(txt.replace(marker,"# Promote the repository's town schemas to the primary learned and tested facts.\nREL = REL_F\nPOOL = POOL_F\n\n\n"+marker))
        elif not dest.exists():
            dest.symlink_to(src)
