"""Construct a separate trainer for short-window fact acquisition; keep the pilot intact."""
from pathlib import Path

out = Path(__file__).resolve().parent
original = out.parent.parent / "engine"
engine = out / "engine"
env = engine / "env"
env.mkdir(parents=True, exist_ok=True)
for path in (original/"data", original/"benchmark", *(original/"env").glob("*.py")):
    if path.name == "train.py":
        continue
    dest = (env if path.suffix == ".py" else engine) / path.name
    if not dest.exists():
        dest.symlink_to(path)
source = (original/"env/train.py").read_text()
changes = [
    ('    observations = {}', '''    acquisition_mask = (lag >= 0) & (lag < 64)
    assert (fw.w0, fw.w1) == (128, 384)
    observations = {}'''),
    ('''        if step >= fw.w1:
            for block in model.blocks:
                block.attn.experiment_mask = visibility''', '''        if step >= fw.w0:
            for block in model.blocks:
                block.attn.experiment_mask = visibility if step >= fw.w1 else acquisition_mask'''),
    ('row.update(window=window, phase2_hash=', 'row.update(acquisition_window=64, window=window, phase2_hash='),
]
for before, after in changes:
    assert source.count(before) == 1
    source = source.replace(before, after)
(env/"train.py").write_text(source)
