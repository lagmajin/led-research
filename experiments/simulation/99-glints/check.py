"""Recheck recorded FHD sample statistics with NumPy only."""

import numpy as np
import json
from pathlib import Path

d = json.loads(Path(__file__).with_name("measurements.json").read_text())
for key in ("old", "guide", "wide"):
    t = d[key]["seconds"]
    assert len(t) == 12 and min(t) > 0
    print(key, "seconds total, median", sum(t), np.median(t))
for area in ("wall", "shelf", "table", "all"):
    a, b, c = [d[k][area] for k in ("old", "guide", "wide")]
    delta = np.subtract(b[0], a[0])
    se = delta.std(ddof=1) / np.sqrt(12)
    noise = np.sqrt(np.array([a[1], b[1], c[1]]) / 12)
    print(
        area,
        "noise",
        noise,
        "drop %, mean change %, paired SE %, equal variance spp estimate",
        100 * (1 - noise[1] / noise[0]),
        100 * delta.mean() / np.mean(a[0]),
        100 * se / np.mean(a[0]),
        384 * b[1] / a[1],
    )
    assert np.all(noise > 0) and abs(delta.mean()) < 5 * se
    if area in ("wall", "all"):
        assert noise[1] < noise[0] * 0.5
assert np.isclose(0.020 * 0.025, 0.100 * 0.005)
for key in ("baseProbe", "wideProbe"):
    a = d[key]
    glass, hits = np.sum(a["counts"], axis=0)
    h = np.array(a["hist"])
    assert h.sum() == 1920 * 1080 and h @ np.arange(17) == hits
    print(key, glass, hits, 100 * hits / glass, h[1:].sum(), h[9:].sum())
    if key == "baseProbe":
        base = glass
print("glass reduction %", 100 * (1 - glass / base))
