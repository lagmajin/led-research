"""Recompute precision weights and audit recorded linear metrics. NumPy only."""

from pathlib import Path
import json, sys
import numpy as np

data = json.loads(
    (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")).read_bytes()
)
cov = np.array(data["cov"])
np.testing.assert_allclose(cov, cov.swapaxes(-2, -1))
assert np.linalg.eigvalsh(cov).min() > 0
vr = cov.diagonal(axis1=-2, axis2=-1)
w = vr[1] / vr.sum(0)
print("calibration", round(data["seconds"], 4))
print("path variances central C,L and equal-count C fraction")
print(np.round(np.stack([vr[0, 0], vr[1, 0], w[0]], 1), 5))
print("total", np.round(cov.sum((2, 3)), 4))
assert np.all((w > 0) & (w < 1))
rng = np.random.default_rng(135)
a, b = [rng.multivariate_normal(np.zeros(4), c[0], size=100000) for c in cov]
v = (a * w[0] + b * (1 - w[0])).sum(1)
expected = sum(t @ c[0] @ t for c, t in zip(cov, [w[0], 1 - w[0]]))
assert abs(v.mean()) < 5 * np.sqrt(expected / len(v))
assert abs(v.var() / expected - 1) < 0.02
print("synthetic variance theory MC", round(expected, 4), round(v.var(), 4))
print("seed arm seconds frame center wet p99 refMAE frameCode teaCode")


def metrics(d):
    return (
        np.array([d["frame"]["avg"], d["tea"]["avg"], d["wet"], d["tea"]["p99"], d["tea"]["mae"]]) * 1e6
    )


for seed, r in data["runs"].items():
    m = r["metrics"]
    assert m["G"]["seconds"] >= m["X"]["seconds"]
    for k, d in m.items():
        vals = metrics(d)
        assert np.isfinite(vals).all()
        print(
            seed,
            k,
            round(d["seconds"], 4),
            *np.round(vals, 6),
            *[round(d.get(i, -1), 6) for i in ["frame_code", "tea_code"]],
        )
    print("enabled", r["enabled"], "weight", np.round(r["weights"], 5))
    if r["enabled"][0] == 0:
        assert m["X"]["tea"] == m["G"]["tea"]
    if seed in map(str, data.get("validation", [])):
        assert m["R"]["seconds"] >= m["X"]["seconds"]
        assert np.all(np.array(r["robust_weights"]) < np.array(r["weights"]))
        assert np.all(np.array(r["robust_weights"]) > 0)
        print("robust", np.round(r["robust_weights"], 6))
for label in ("seeds", "held", "validation"):
    if label not in data:
        continue
    batch = [data["runs"][str(i)]["metrics"] for i in data[label]]
    for k in batch[0]:
        delta = np.array([metrics(r[k]) / metrics(r["X"]) - 1 for r in batch])
        print(label, k, "mean %", np.round(100 * delta.mean(0), 5), "nonworse", (delta <= 0).sum(0))
if "validation" in data:
    batch = [data["runs"][str(i)]["metrics"] for i in data["validation"]]
    for key in ["frame_code", "tea_code", "wet99"]:
        diffs = np.array([v["R"][key] / v["X"][key] - 1 for v in batch])
        print(key, "change %", np.round(100 * diffs, 5), round(100 * diffs.mean(), 5))

if len(sys.argv)==1:
    assert len(data["validation"])==3
    for seed in data["validation"]:
        sample=data["runs"][str(seed)]["metrics"]
        assert sample["R"]["seconds"]<=30
        assert np.all(metrics(sample["R"])<=metrics(sample["X"]))
        assert sample["R"]["items"][0]["blocks"]==sample["X"]["items"][0]["blocks"]
