"""Latent-wavelength mixture proposal, independent Monte Carlo checks."""

import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sodium109_sensor import BASE_MIX, BAND_START, BAND_WIDTH

b = BASE_MIX
start = BAND_START
width = BAND_WIDTH
count = 4
assert 0 < b < 1 and 0 < start and start + width < 0.25


def density(u):
    p = u - np.floor(4 * u) * 0.25
    return b + (1 - b) / (count * width) * ((p >= start) & (p < start + width))


def sample(t):
    j = np.minimum(np.floor(t * count), count - 1)
    guided = start + 0.25 * j + width * (t * count - j)
    return guided


# Integral of q is one, with positive baseline everywhere.
print("base_mix band_width min_q max_q integral_q")
high = density(np.array([start + width / 2]))[0]
print(f"{b:.6f} {width:.9f} {b:.6f} {high:.6f} {b + (high - b) * 4 * width:.6f}")
assert abs(b + (high - b) * 4 * width - 1) < 1e-12

rng = np.random.default_rng(109)
n = 600000
base = rng.random(n)
choice = rng.random(n)
u = np.where(choice < b, rng.random(n), sample(rng.random(n)))
q = density(u)
phase_base = base - np.floor(4 * base) * 0.25
phase_u = u - np.floor(4 * u) * 0.25
# A synthetic spectral contribution, smooth and sharply concentrated in-band.
sig = width / 5


def f(z):
    return 0.001 + np.exp(-0.5 * ((z - (start + width / 2)) / sig) ** 2)


ref = 0.001 + 4 * sig * math.sqrt(2 * math.pi) * math.erf(0.125 / (math.sqrt(2) * sig))
print("integrand reference baseline_mean guided_mean baseline_stderr guided_stderr")
for name, a, g, exact in [
    ("narrow", f(phase_base), f(phase_u) / q, ref),
    ("flat", np.ones(n), 1 / q, 1.0),
]:
    ma = float(a.mean())
    mg = float(g.mean())
    sa = float(a.std(ddof=1) / np.sqrt(n))
    sg = float(g.std(ddof=1) / np.sqrt(n))
    print(name, *(f"{x:.9f}" for x in (exact, ma, mg, sa, sg)))
    assert abs(ma - exact) < 5 * sa + 1e-12
    assert abs(mg - exact) < 5 * sg
    if name == "narrow":
        assert sg < sa
    else:
        assert sg > 1e-4

# Aggregate means and per-pixel errors from the recorded independent-pass Gram matrices.
import json

m = json.loads((Path(__file__).resolve().parent / "measurements.json").read_text())
assert m["water_pixels"] == 70911 and m["image_pixels"] == 1920 * 1080


def se_rms(entry):
    g = np.asarray(entry["gram"], dtype=np.float64)
    n = g.shape[0]
    assert g.shape == (4, 4) and np.allclose(g, g.T)
    assert np.linalg.eigvalsh(g).min() > -1e-18
    v = (np.trace(g) - g.sum() / n) / (n * (n - 1))
    assert v >= -1e-18
    return np.sqrt(max(0, v))


print("case spp seconds water_mean water_stderr_rms water_stderr_p95 other_stderr_rms")
for k in ("baseline4096", "guided4096", "guided_time", "baseline16384", "guided16384"):
    row = m["cases"][k]
    print(
        k,
        row["spp"],
        f"{row['seconds']:.3f}",
        f"{row['water']['mean']:.9g}",
        f"{se_rms(row['water']):.9g}",
        f"{row['water']['stderr_p95']:.9g}",
        f"{se_rms(row['other']):.9g}",
    )
b = m["cases"]["baseline4096"]
g = m["cases"]["guided4096"]
d = np.array(g["water"]["pass_means"]) - np.array(b["water"]["pass_means"])
print(
    "paired_water_mean_difference",
    f"{d.mean():.9g}",
    "paired_stderr",
    f"{d.std(ddof=1) / 2:.9g}",
)
print(
    "water_stderr_ratio_guided_to_baseline",
    f"{se_rms(g['water']) / se_rms(b['water']):.6f}",
)
assert abs(d.mean()) < 5 * d.std(ddof=1) / 2
assert se_rms(g["water"]) < se_rms(b["water"])
assert se_rms(m["cases"]["guided_time"]["water"]) < se_rms(b["water"])

print("abandoned_srf_trial_spp256_640x360_rgb_mean")
for name in ("srf_source_only", "baseline_with_sky"):
    print(name, *(f"{x:.9g}" for x in m["srf_trial"][name]))
