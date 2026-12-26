"""Numeric regression on stored observations; no GPU dependencies."""

from pathlib import Path
import json, sys
import numpy as np

here = Path(__file__).resolve().parent
renderer = here.parents[2] / "renderer"
sys.path.insert(0, str(renderer))
from guide93 import learn
from panels94 import field

model = json.loads((renderer / "counter94.json").read_text())
x = np.random.default_rng(94).uniform(-2.7, 2.7, (64, 6))
x -= x.mean(1, keepdims=True)
q0 = np.array([1, 4, 7.8, 9, 9, 7.2]) / 38
for y, m in zip(model["loss"], model["mult"]):
    fit, _ = learn(x / 1.5, np.array(y))
    assert np.allclose(fit**1.5, m)
    q = 0.9 * q0 * m / (q0 @ m) + 0.1 * q0
    assert np.all(q > 0) and np.isclose(q.sum(), 1)
    print("proposal", q)
    f = np.random.default_rng(942).random((128, 6))
    assert np.allclose((q * (f / q)).sum(1), f.sum(1), atol=1e-14, rtol=0)

i = np.arange(4096)
z = (i + 0.5) / 2048 - 1
a = i * 2.3999632297
r = np.sqrt(1 - z * z)
u = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
y = field(u)
err = abs(y - field(u, 18))
print(
    "panel mean,min,max,p95 error,max error",
    y.mean(),
    y.min(),
    y.max(),
    np.percentile(err, 95),
    err.max(),
)
assert abs(y.mean() - 1) < 1e-4 and err.max() < 0.025
report = json.loads((here / "metrics.json").read_text())
for mode in ("spp", "time"):
    a, b = report[mode]["baseline"], report[mode]["neural"]
    assert (
        a["spp"] == b["spp"] == 64
        if mode == "spp"
        else a["budget"] == b["budget"] == 36
    )
    print(mode)
    for key in [
        "spp",
        "seconds",
        "noise",
        "noiseY",
        "linearRMSE",
        "displayRMSE",
        "wall",
        "table",
        "bar",
        "shelf",
        "meanY",
    ]:
        print(key, a[key], b[key], 100 * (b[key] / a[key] - 1))
    print(
        "mean difference in SE",
        abs(a["meanY"] - b["meanY"]) / np.hypot(a["seY"], b["seY"]),
    )
