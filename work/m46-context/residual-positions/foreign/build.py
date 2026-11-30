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
def patch(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
patch('    fed_hash = hashlib.sha256()','''    assert mode=="split" and route=="near" and omit=="boundary"
    foreign_hash=hashlib.sha256()
    foreign_shifts=document_shifts(train,starts_by_step)
    fed_hash = hashlib.sha256()''')
patch('                _, connected_loss = model(x,y)','''                fx,fy=change_prefix(x,y,foreign_shifts[step-fw.w1])
                for arr in (fx,fy):
                    foreign_hash.update(arr.detach().cpu().contiguous().numpy().tobytes())
                _, connected_loss = model(fx,fy)''')
patch("row.update(route=route","row.update(foreign_shifts=foreign_shifts, foreign_sha256=foreign_hash.hexdigest(), route=route")
(env/"train.py").write_text(s)
