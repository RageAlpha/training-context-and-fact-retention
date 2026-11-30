"""Re-use the validated short-acquisition trainer and the previous web instrument."""
from pathlib import Path

out=Path(__file__).resolve().parent
old=out.parent/"equal-web-score"
src=out.parent/"matched-low-lr/acquisition/engine"
env=out/"engine/env"
env.mkdir(parents=True,exist_ok=True)
for path in (src/"data",src/"benchmark",*(src/"env").glob("*.py")):
    if path.name=="train.py": continue
    dest=(env if path.suffix==".py" else env.parent)/path.name
    if not dest.exists(): dest.symlink_to(path)
short=(src/"env/train.py").read_text()
instrument=(old/"engine/env/train.py").read_text()
measures=instrument[instrument.index("    panel_tokens = "):instrument.index("    def one_step(")]
measures+='''        for block in model.blocks:
            block.attn.experiment_mask = acquisition_mask
        try:
            score = evaluate(model, panel_tokens, byte_table, cfg, 64, device=dev)
            assert score["eval_tokens"] == 16384
            observations[gap_step]["short_web"] = score["val_loss"]
        finally:
            for block in model.blocks:
                block.attn.experiment_mask = None
'''
start=short.index("    def measure(gap_step):")
end=short.index("    def one_step(",start)
short=short[:start]+measures+short[end:]
before="        if step + 1 - fw.w1 in (8, 32, 64, 128):"
assert short.count(before)==1
short=short.replace(before,"        if step + 1 > fw.w1 and (step + 1 - fw.w1) % 2 == 0:")
(env/"train.py").write_text(short)
for name in ("run.py","analyze.py","panel_swap.py","targets.json"):
    text=(old/name).read_text()
    if name=="run.py":
        text=text.replace('choices=("pilot","fresh")','choices=("fresh",)')
        text=text.replace('assert r["window"]==window and all','assert r["acquisition_window"]==64 and r["window"]==window and all')
    if name=="analyze.py":
        text=text.replace('p=row["probes"]','assert row["acquisition_window"]==64\n            p=row["probes"]')
    f=out/name
    if f.exists(): assert f.read_text()==text
    else: f.write_text(text)
