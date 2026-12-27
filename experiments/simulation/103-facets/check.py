"""NumPy verification of measured PSFs, optical bridge and paired noise."""

import sys, json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "renderer"))
from camera103 import kernels, weights, veil

d = json.loads((here / "measurements.json").read_text())
k = kernels()
assert k.shape == (2, 6, 8, 25, 25) and k.min() >= 0
assert np.max(abs(k.sum((-1, -2)) - 1)) < 1e-12
x = np.arange(-12, 13)
assert (
    abs((k * x).sum((-1, -2))).max() < 1e-12
    and abs((k * x[:, None]).sum((-1, -2))).max() < 1e-12
)
for axis, n in [(1920, 8), (1080, 6)]:
    assert np.allclose(weights(axis, n).sum(0), 1)
for w, band in zip([630, 550], k):
    radius = np.sqrt((band * (x * x + x[:, None] ** 2)).sum((-1, -2)))
    print(w, "RMS radius min median max", np.percentile(radius, [0, 50, 100]))
for wave, width in d["bridge"]:
    assert np.isclose(width, 0.44 * wave * 0.001 * 16 / 18.75)
a = np.ones((100, 100, 3))
a[0, 0] = 0
b = veil(a)
print("VGI %", 100 * b[0, 0, 0] / b[5, 5, 0])
assert np.allclose(b.mean(), a.mean()) and abs(b[0, 0, 0] / b[5, 5, 0] - 0.00391) < 1e-6
assert d["hit"][0] + d["hit"][2] - d["hit"][3] == d["hit"][1]
print("post hits", d["hit"], "response", d["offpeak"], d["onpeak"])
for region, row in d["pairs"].items():
    g = np.array(row["gram"])
    assert g.shape == (8, 8) and np.linalg.eigvalsh(g).min() > -1e-17
    raw = g.mean()
    var = (np.trace(g) - 8 * raw) / 56
    ref = d["off-raw"][region][0]
    print(
        region,
        row["count"],
        "raw,noise,corrected %",
        np.sqrt([raw, var, max(0, raw - var)]) * 100 / ref,
    )
    for mode in ["off-raw", "on-raw", "on-both", "on-two-veil"]:
        print(mode, "mean,p99", d[mode][region])
    print(
        "raw glint p99 change %",
        100 * (d["on-raw"][region][1] / d["off-raw"][region][1] - 1),
    )
