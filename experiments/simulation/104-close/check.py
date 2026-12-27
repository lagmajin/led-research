"""Recompute linear-light sampling statistics from compact Gram matrices."""

import sys, json
from pathlib import Path
import numpy as np

d = Path(__file__).resolve().parent
sys.path.insert(0, str(d.parents[2] / "renderer"))
from psf104 import A, SIG, MASS, ALPHA

# Check discrete integral of each separable Gaussian on +/- 10 sigmas.
x = np.arange(-7100, 7101)[:, None]
norm = np.exp(-0.5 * (x / SIG) ** 2).sum(0)
assert np.allclose(A @ (norm**2 / (np.sqrt(2 * np.pi) * SIG)), MASS, rtol=1e-12, atol=0)
assert np.all((MASS > 0) & (MASS < 1))
print("wing RGB %", *(round(float(x * 100), 4) for x in MASS))
print("focused axial neighbor", *np.exp(-ALPHA))
data = json.loads((d / "data.json").read_text())


def stats(g):
    g = np.array(g)
    n = len(g)
    assert np.allclose(g, g.T) and np.linalg.eigvalsh(g).min() > -1e-17
    v = (g.trace() - g.sum() / n) / (n * (n - 1))
    return np.sqrt(max(0, v)), np.sqrt(max(0, g.mean() - v))


print("tag pixels mean raw999 core999 full999 noise pairedNoise effect (x1e6)")
for name, row in data.items():
    assert len(row["gram"]) * 32 == int(name[-3:])
    noise = stats(row["gram"])[0]
    paired, effect = stats(row["delta"])
    print(
        name,
        row["pixels"],
        *(
            f"{v * 1e6:.3f}"
            for v in (
                row["raw"][0],
                row["raw"][2],
                row["core"][2],
                row["full"][2],
                noise,
                paired,
                effect,
            )
        ),
    )
for tag in ["plain", "glass"]:
    g = data[tag + "512"]["gram"]
    assert np.allclose(
        np.array(g)[:8, :8], data[tag + "256"]["gram"], rtol=1e-9, atol=1e-18
    )
    assert stats(g)[0] < stats(data[tag + "256"]["gram"])[0]
for k in ("raw", "core", "full"):
    assert data["base256"][k][2] < data["wood256"][k][2] < data["old256"][k][2]
paired, effect = stats(data["glass512"]["delta"])
assert effect > paired
assert abs(effect / stats(data["glass256"]["delta"])[1] - 1) < 0.01
