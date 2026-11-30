from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/"prefix-mechanism/loss-control/engine"
env=out/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for src in (base/"data",base/"benchmark",*(base/"env").glob("*.py")):
    if src.name=="train.py": continue
    dst=(env if src.suffix==".py" else env.parent)/src.name
    if not dst.exists(): dst.symlink_to(src)
s=(base/"env/train.py").read_text()
def patch(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
patch("    fed_hash = hashlib.sha256()",'''    route = os.environ["RESIDUAL_ROUTE"]
    boundary_k = int(os.environ["RESIDUAL_K"])
    assert 8 <= boundary_k <= 256
    assert route in ("plain","near","far")
    if route != "plain":
        assert mode == "split" and omit == "boundary"
    connected = attention_mask("continuous",dev)
    pos = torch.arange(512,device=dev)
    near = (pos >= 264) & (pos < 256+boundary_k)
    use_connected = near if route=="near" else pos >= 256+boundary_k
    fed_hash = hashlib.sha256()''')
patch("            _, loss = model(x,y)",'''            _, loss = model(x,y)
            if route != "plain":
                for block in model.blocks:
                    block.attn.experiment_mask = connected
                _, connected_loss = model(x,y)
                loss = torch.where(use_connected[None,:], connected_loss, loss)''')
patch("row.update(omit=omit","row.update(route=route, boundary_k=boundary_k, omit=omit")
(env/"train.py").write_text(s)
