from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/"loss-control/engine"
env=out/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for source in [base/"benchmark",base/"data",*(base/"env").glob("*.py")]:
    if source.name=="train.py": continue
    dest=(env if source.suffix==".py" else env.parent)/source.name
    if not dest.exists(): dest.symlink_to(source)
src=(base/"env/train.py").read_text()
old='    observations = {}'
assert src.count(old)==1
src=src.replace(old,'''    counter_updates = []
    probe_shifts = document_shifts(train, starts_by_step)
    observations = {}''')
old='        if one_step(step, a.steps):'
assert src.count(old)==1
src=src.replace(old,'''        if step-fw.w1 in (0,32,64,96):
            assert mode=="split" and omit=="none"
            def old_bits():
                model.eval()
                with torch.no_grad():
                    _, bits = fw._score(model,dev,range(fw.n_eval))
                model.train()
                ix = np.array([c=="1" for c in observations[0]["per_fact_ok"]])
                return float(bits.reshape(-1)[ix].mean())
            before = old_bits()
            state = snap()
            auth_hash, fed_state = token_hash.copy(), fed_hash.copy()
            for alt, dropped in (("split","none"),("continuous","none"),("foreign","none"),("split","boundary"),("split","placebo")):
                restore(copy.deepcopy(state))
                mode, omit, shifts = alt, dropped, probe_shifts
                visibility = attention_mask(mode,dev)
                one_step(step,a.steps)
                after = old_bits()
                counter_updates.append(dict(step=step-fw.w1,mode=mode,omit=omit,before=before,after=after))
            restore(copy.deepcopy(state))
            token_hash, fed_hash = auth_hash, fed_state
            mode, omit, shifts = "split", "none", []
            visibility = attention_mask(mode,dev)
        if one_step(step, a.steps):''')
old='row.update(omit=omit'
assert src.count(old)==1
src=src.replace(old,'row.update(counter_updates=counter_updates, omit=omit')
(env/"train.py").write_text(src)
