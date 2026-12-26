"""NumPy checks against independent optical references and stored paired moments."""

from pathlib import Path
import numpy as np
import json

d = json.loads(Path(__file__).with_name("measurements.json").read_text())
Y = np.array([0.2126, 0.7152, 0.0722])
sky = np.asarray(d["upperRows"])
t = (np.arange(len(sky)) + 0.5) * np.pi / (2 * len(sky))
grey = 0.18 * np.pi / (2 * len(sky)) * np.sin(2 * t) @ sky
dx = (d["width"] * (0.5 + 69 / 360) - 0.5) % 1
mirror = np.array([0.25, 0.75]) @ np.array(d["mirrorTexels"]).reshape(2, 6)
mirror = np.array([1 - dx, dx]) @ mirror.reshape(2, 3)
r = ((1.52 - 1) / (1.52 + 1)) ** 2
tau = np.exp(-0.01 * 50)
slab = r + (1 - r) ** 2 * tau / (1 - r * tau)
for v in ("cuda_ad_rgb", "cuda_ad_spectral"):
    for k, target in [("slab", slab), ("grey", grey @ Y), ("mirror", mirror @ Y)]:
        result = np.mean(d[v][k], 0) @ Y
        if k == "slab":
            result /= np.mean(d[v]["blank"], 0) @ Y
        print(v, k, target, result, 100 * (result / target - 1))
        assert abs(result / target - 1) < 0.02
for region, rows in d["stats"].items():
    base = rows["photo" if region == "all" else "base"]
    print(
        region,
        base["count"],
        "mean delta%, raw and corrected rms / mean %, upper delta%, channels %",
    )
    for k, z in rows.items():
        assert np.isclose(z["mean"], np.array(z["rgb"]) @ Y)
        print(
            k,
            100 * (z["mean"] / base["mean"] - 1),
            100 * np.sqrt(z["mse"]) / base["mean"],
            100 * np.sqrt(max(0, z["mse"] - z["residual"])) / base["mean"],
            100 * (z["p95"] / base["p95"] - 1),
            100 * (np.array(z["rgb"]) / base["rgb"] - 1),
        )

for k, z in d["footprint"].items():
    print(
        k,
        "mean %, relative L2 %, MC residual %",
        100 * (z["mean"] - 1),
        100 * np.sqrt(z["mse"] / z["y2"]),
        100 * np.sqrt(z["mc"] / z["y2"]),
    )
assert d["footprint"]["rgb"]["mse"] < d["footprint"]["photo"]["mse"]
for k, (lo, mid, hi) in d["patch"].items():
    print(k, "wood patch median and EV", mid, np.log2(hi / lo))
for region, k in [("top", "bare"), ("glass", "clear")]:
    z = d["stats"][region]
    assert z[k]["mse"] - z[k]["residual"] > z["deep"]["mse"]

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from camera102 import kernels

psf, halo = kernels()
assert np.allclose(psf.sum((0, 1)), 1) and np.isclose(halo.sum(), 1)
assert np.all(psf >= 0) and np.allclose(psf, psf[::-1, ::-1])
print("central RGB, halo outside center", psf[40, 40], 1 - halo[180, 180])
# Sixth angular harmonic of the green PSF on a fixed annulus.
x = np.arange(-64, 65)
radius = np.hypot(x[:, None], x)
ring = (radius >= 12) & (radius <= 28)
phase = np.exp(6j * np.arctan2(x[:, None], x))


def streak(r):
    src = (radius <= r).astype(float)
    src /= src.sum()
    g = np.fft.irfft2(
        np.fft.rfft2(src) * np.fft.rfft2(np.fft.ifftshift(np.pad(psf[:, :, 1], 24))),
        s=src.shape,
        axes=(0, 1),
    )
    assert np.isclose(g.sum(), 1)
    return abs(np.sum((g * phase)[ring])) / g[ring].sum()


print("sixfold point vs disk r=10", streak(0), streak(10))
assert streak(0) > streak(10)
