"""Independent target/score checks and balanced width-transfer diagnostic."""
import importlib.util
import json

import numpy as np

import evaluate as e
from laws import holdout

rows = e.extract()
spec = importlib.util.spec_from_file_location("original", e.TOPIC/"residual-positions/stats.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
for r in rows:
    expected = original.score(json.loads((e.TOPIC / r["source"]).read_text()))[0]
    np.testing.assert_allclose(r["retention"], expected, atol=1e-10, rtol=0)

predictions = e.evaluate(rows)
reference = holdout(lambda rs, _: e.fit(rs, "saturation"), lambda fitted, rs, _: e.predict(fitted, rs),
                    rows, np.array([r["retention"] for r in rows]), ["condition","width"])
for axis, (score, _) in reference.items():
    subset = [r for r in predictions if r["axis"] == axis and r["model"] == "saturation"]
    np.testing.assert_allclose(score, e.metrics(subset)["r2"], atol=1e-12)

rows = [r for r in rows if r["task"] == "people" and r["k"] in (0,4,256)]
assert len(rows) == 48
records = [r for r in e.evaluate(rows) if r["axis"] == "width" and r["model"] == "saturation"]
lines = ["Checked every target against the previous scoring implementation and both main R² values against fit/laws.py holdout.",
         "Matched width test: only people, k=0/4/continuous, both widths, all 8 seeds."]
for label, subset in [("pooled", records)] + [(w, [r for r in records if r["width"] == w]) for w in (192,384)]:
    lines.append(f"{label}: {e.metrics(subset)}")
(e.OUT/"verification.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
