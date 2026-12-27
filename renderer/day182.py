import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "182-halo"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
from day170 import m

mu = (np.arange(128)[:, None] + 0.5) / 128
phi = (np.arange(360) + 0.5) * np.pi / 180
from solar_acceptance import acceptance

rows = []
rings = []
sensitivity = []
for idx, (day, h) in enumerate(keys):
    day = int(day)
    beam = old.record("SkyIrradiance", day, h)[2]
    if beam <= 100:
        continue
    grid = old.prev.sky(day, h, exclude=False)
    w = m.position(day, h)
    dot = mu * w[2] + np.sqrt(1 - mu**2) * (np.cos(phi) * w[0] + np.sin(phi) * w[1])
    angle = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    for count in [6, 11, 22, 44]:
        edges = np.linspace(2.5, 8, count + 1)
        bins = np.searchsorted(edges, angle, side="right") - 1
        inside = (bins >= 0) & (bins < count)
        vals = grid[inside]
        group = bins[inside]
        low = np.full(count, np.inf)
        np.minimum.at(low, group, vals)
        sensitivity.append(
            [
                idx,
                count,
                vals.sum(),
                low[group].sum(),
                np.minimum.accumulate(low)[group].sum(),
            ]
        )
    residual = grid * (angle >= 2.5)
    ceiling = np.inf
    for j in range(11):
        mask = (angle >= 2.5 + 0.5 * j) & (angle < 3 + 0.5 * j)
        val = grid[mask]
        ceiling = min(ceiling, val.min())
        residual[mask] -= ceiling
        rings.append([idx, j, len(val), val.min(), val.sum(), ceiling])
    for mode, x in enumerate(
        [grid * (angle >= 8), old.prev.sky(day, h, exclude=True, mask=2.5), residual]
    ):
        norm = 2 * np.mean(mu * x)
        with patch.object(old.prev, "sky", return_value=x / norm):
            u(h, day)
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        for seed in [176, 177]:
            rows.append([idx, mode, seed, norm, *old.prev.meter(sc, 65536, seed)[:, 1]])
np.savetxt(out / "width.csv", sensitivity, delimiter=",")
np.savetxt(out / "rings.csv", rings, delimiter=",")
np.savetxt(out / "meter.csv", rows, delimiter=",")
