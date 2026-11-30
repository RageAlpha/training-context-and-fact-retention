"""Build an instrumented private copy of the existing long-acquisition trainer."""
from pathlib import Path

out=Path(__file__).resolve().parent
src=out.parent/"engine"
env=out/"engine/env"
env.mkdir(exist_ok=True,parents=True)
for path in (src/"data",src/"benchmark",*(src/"env").glob("*.py")):
    if path.name=="train.py":
        continue
    dst=(env if path.suffix==".py" else env.parent)/path.name
    if not dst.exists():
        dst.symlink_to(path)
s=(src/"env/train.py").read_text()
before='    def measure(gap_step):'
after='''    panel_tokens = np.memmap(os.path.join(DATA,"val.bin"),dtype=np.uint16,mode="r")
    byte_table = token_bytes(TOKF)
    def measure(gap_step):'''
assert s.count(before)==1
s=s.replace(before,after)
before='    def one_step(step, T_end, trunk=True):'
after='''        for label, offset in (("web",0), ("audit_web",FINEWEB_TEST_SEQ*cfg.seq_len)):
            score = evaluate(model, panel_tokens[offset:], byte_table, cfg, 64, device=dev)
            assert score["eval_tokens"] == 16384
            observations[gap_step][label] = score["val_loss"]
    def one_step(step, T_end, trunk=True):'''
assert s.count(before)==1
s=s.replace(before,after)
before='        if step + 1 - fw.w1 in (8, 32, 64, 128):'
assert s.count(before)==1
s=s.replace(before,'        if step + 1 > fw.w1 and (step + 1 - fw.w1) % 2 == 0:')
(env/"train.py").write_text(s)
