"""Recompute noise from the Gram matrices of disjoint fixed-budget frames."""

import json
from pathlib import Path
import numpy as np

d = json.loads(Path(__file__).with_name("measurements.json").read_text())
length = np.hypot(28, 70)
assert np.isclose(0.025 * 20, 0.025 * 20 / length * length)
print("width mm and relative radiance", length, 0.025 * 20 / length)
for key in ("old", "fold"):
    p = d[key]["probe"]
    n, m = np.sum(p["counts"], axis=0)
    h = np.array(p["hist"])
    assert h @ np.arange(17) == m and h.sum() == 1920 * 1080
    print(key, n, m, 100 * m / n, h[1:].sum(), h[9:].sum())
    if key == "old":
        original = n
print("glass loss %", 100 * (1 - n / original))
for key in ("old", "fold", "focus", "control"):
    t = np.array([row[1:] for row in d["times"] if row[0] == key])
    assert np.array_equal(t[:, 0], np.arange(6)) and np.all(
        (t[:, 1] > 0) & (t[:, 2] <= 9) & (t[:, 3] > 9)
    )
    spp = int(t[:, 1].sum() * 4)
    print(
        key,
        "spp outside/inside, used, with overruns",
        spp,
        spp * (2 if key in ("focus", "control") else 1),
        *t[:, 2:].sum(0),
    )


def estimate(g):
    n = len(g)
    return np.sqrt((np.trace(g) - g.sum() / n) / (n * (n - 1)))


for area in d["old"]["regions"]:
    means = []
    loo = []
    noise = []
    for key in ("old", "fold", "focus", "control"):
        r = d[key]["regions"][area]
        g = np.array(r["gram"])
        assert np.allclose(g, g.T) and np.linalg.eigvalsh(g).min() > -1e-16
        means.append(np.mean(r["mean"]))
        noise.append(estimate(g))
        loo.append(
            np.array(
                [
                    estimate(np.delete(np.delete(g, j, axis=0), j, axis=1))
                    for j in range(6)
                ]
            )
        )
    print(
        area,
        "Y",
        *means,
        "noise",
        *noise,
        "change %",
        100 * (noise[2] / noise[1] - 1),
        "mean change %",
        100 * (means[2] / means[1] - 1),
    )
    print(
        "control vs fold: noise,mean %",
        100 * (noise[3] / noise[1] - 1),
        100 * (means[3] / means[1] - 1),
    )
    print("fold vs old: noise %", 100 * (noise[1] / noise[0] - 1))
    delta = 100 * (loo[2] / loo[1] - 1)
    print("leave one round out: min max change %", delta.min(), delta.max())
    assert np.all(np.isfinite(noise)) and min(noise) > 0

for name in ("old", "fold", "focus", "control"):
    p = np.array(d[name]["profiles"])
    assert p.shape == (6, 7)
    contrast = p[:, 3] - 0.5 * (p[:, 0] + p[:, -1])
    print(
        name,
        "on new specular cores: mean Y over +/-3 px, peak minus flanks, SE",
        p.mean(0),
        contrast.mean(),
        contrast.std(ddof=1) / np.sqrt(6),
    )
