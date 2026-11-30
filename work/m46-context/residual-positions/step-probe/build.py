from pathlib import Path
here=Path(__file__).resolve().parent
engine=here.parent.parent/"prefix-mechanism/loss-control/engine"
env=here/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for source in [engine/"data",engine/"benchmark",*(engine/"env").glob("*.py")]:
    if source.name=="train.py": continue
    dest=(env if source.suffix==".py" else env.parent)/source.name
    if not dest.exists(): dest.symlink_to(source)
src=(engine/"env/train.py").read_text()
def change(old,new):
    global src
    assert src.count(old)==1
    src=src.replace(old,new)
change("    observations = {}", "    swaps = []\n    observations = {}")
change("        if one_step(step, a.steps):",'''        if (step-fw.w1) % 16 == 0:
            assert mode=="split" and omit=="boundary"
            initial=snap()
            auth_hash, fed_state=token_hash.copy(), fed_hash.copy()
            weights={}
            for layout in ("split","continuous"):
                restore(copy.deepcopy(initial))
                visibility=attention_mask(layout,dev)
                one_step(step,a.steps)
                weights[layout]={name:p.detach().clone() for name,p in model.named_parameters()}
            ix=np.array([v=="1" for v in observations[0]["per_fact_ok"]])
            model.eval()
            groups={}
            for name,param in model.named_parameters():
                if ".attn." in name: g=1
                elif ".ffn." in name: g=2
                else: g=4
                groups[name]=g
            assert set(groups.values())=={1,2,4}
            with torch.no_grad():
                for mask in range(8):
                    for name,param in model.named_parameters():
                        source="continuous" if mask & groups[name] else "split"
                        param.copy_(weights[source][name])
                    _,bits=fw._score(model,dev,range(fw.n_eval))
                    swaps.append(dict(step=step-fw.w1,mask=mask,bits=float(bits.reshape(-1)[ix].mean())))
            restore(copy.deepcopy(initial))
            token_hash,fed_hash=auth_hash,fed_state
            visibility=attention_mask("split",dev)
        if one_step(step, a.steps):''')
change("row.update(omit=omit","row.update(swaps=swaps, groups=groups, omit=omit")
(env/"train.py").write_text(src)
