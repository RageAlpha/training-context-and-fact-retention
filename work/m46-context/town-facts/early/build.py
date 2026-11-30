from pathlib import Path
here=Path(__file__).resolve().parent
for task in ("people","town"):
    source=here.parent/"read" if task=="town" else here.parent.parent/"residual-positions/full-targets/engine"
    env=here/task/"env"
    env.mkdir(parents=True,exist_ok=True)
    for src in (source/"data",source/"benchmark",*(source/"env").glob("*.py")):
        target=(env if src.suffix==".py" else env.parent)/src.name
        if src.name=="train.py":
            code=src.read_text()
            assert code.count("assert 8 <= boundary_k <= 256")==1 and "(pos >= 256)" in code
            target.write_text(code.replace("assert 8 <= boundary_k <= 256","assert 1 <= boundary_k <= 256"))
        elif not target.exists():target.symlink_to(src)
