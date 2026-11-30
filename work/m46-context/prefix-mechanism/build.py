from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/"segment-length-512/engine"
engine=out/"engine"
env=engine/"env"
env.mkdir(parents=True,exist_ok=True)
for source in [base/"data",base/"benchmark",*(base/"env").glob("*.py"),out/"intervention.py"]:
    if source.name=="train.py": continue
    link=(env if source.suffix==".py" else engine)/source.name
    if not link.exists(): link.symlink_to(source)
source=(base/"env/train.py").read_text()
def change(old,new):
    global source
    assert source.count(old)==1,old
    source=source.replace(old,new)
change("    observations = {}",'''    from intervention import attention_mask, change_prefix, document_shifts
    mode = os.environ["M46_PREFIX"]
    assert window == 128 and cut == (mode == "split")
    visibility = attention_mask(mode,dev)
    shifts = document_shifts(train, starts_by_step) if mode=="foreign" else []
    fed_hash = hashlib.sha256()
    observations = {}''')
change("            _, loss = model(xy[:, :-1], xy[:, 1:])",'''            x, y = xy[:, :-1], xy[:, 1:]
            if mode == "foreign":
                x, y = change_prefix(x, y, shifts[step-fw.w1])
            for arr in (x,y):
                fed_hash.update(arr.detach().cpu().contiguous().numpy().tobytes())
            _, loss = model(x,y)''')
change("row.update(training_span=512", "row.update(prefix_mode=mode, fed_sha256=fed_hash.hexdigest(), shifts=shifts, training_span=512")
(env/"train.py").write_text(source)
