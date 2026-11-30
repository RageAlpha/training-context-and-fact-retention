from pathlib import Path
import difflib
root=Path.cwd()
out=root/'work/m46-context'
src=root/'families/llm/testbed-facts-v1'
dest=out/'engine'
(dest/'env').mkdir(exist_ok=True,parents=True)
for name in ('data','benchmark'):
 p=dest/name
 if not p.exists():p.symlink_to(src/name,target_is_directory=True)
patch=[]
def change(s,before,after):
 assert s.count(before)==1,before
 return s.replace(before,after)
for f in (src/'env').glob('*.py'):
 p=dest/'env'/f.name
 if f.name not in ('train.py','model.py'):
  if not p.exists():p.symlink_to(f)
  continue
 orig=f.read_text()
 s=orig
 if f.name=='model.py':
  s=change(s,'from official import mg','from functools import cached_property')
  # Dense experiments need no external MoE dispatch. Load the original dependency at first MoE instantiation.
  s=change(s,'class MoE(nn.Module):','class MoE(nn.Module):\n    def __new__(cls, *args, **kwargs):\n        global mg\n        from official import mg\n        return super().__new__(cls)\n')
  s=s.replace('from functools import cached_property\n','')
  s=change(s,'y = F.scaled_dot_product_attention(q, k, v, is_causal=True)','mask = getattr(self, "experiment_mask", None)\n            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)')
 else:
  s=change(s,'    def one_step(step, T_end, trunk=True):','''    import hashlib
    token_hash = hashlib.sha256()
    window = int(os.environ["M46_WINDOW"])
    positions = torch.arange(cfg.seq_len, device=dev)
    lag = positions[:, None] - positions[None, :]
    visibility = (lag >= 0) & (lag < window)
    expected = torch.arange(1, cfg.seq_len + 1, device=dev).clamp(max=window)
    assert torch.equal(visibility.sum(1), expected)
    observations = {}
    def measure(gap_step):
        stats = fw.evaluate(model, dev, fw.w1 + gap_step)
        observations[gap_step] = {key: stats[key] for key in
            ("bits_by_k", "acc_by_k", "per_fact_ok", "per_fact_bits")}
    def one_step(step, T_end, trunk=True):''')
  s=change(s,'        xy = torch.from_numpy(xy).to(dev)','''        if step >= fw.w1:
            assert not bt
            token_hash.update(xy.tobytes())
        xy = torch.from_numpy(xy).to(dev)''')
  s=change(s,'        with amp():\n            _, loss = model(xy[:, :-1], xy[:, 1:])','''        if step >= fw.w1:
            for block in model.blocks:
                block.attn.experiment_mask = visibility
        with amp():
            _, loss = model(xy[:, :-1], xy[:, 1:])
        for block in model.blocks:
            block.attn.experiment_mask = None''')
  s=change(s,'        if one_step(step, a.steps):','''        if step == fw.w1:
            measure(0)
        if one_step(step, a.steps):''')
  s=change(s,'        for j_ in _dr.get("gt", {}):','''        if step + 1 - fw.w1 in (8, 32, 64, 128):
            measure(step + 1 - fw.w1)
        for j_ in _dr.get("gt", {}):''')
  s=change(s,'        if a.out:\n            os.makedirs','''        row.update(window=window, phase2_hash=token_hash.hexdigest(), probes=observations)
        if a.out:
            os.makedirs''')
 p.write_text(s)
 patch.extend(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile=str(f.relative_to(root)),tofile=str(p.relative_to(root))))
(out/'engine.patch').write_text(''.join(patch))