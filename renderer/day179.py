from day170 import setup, change, configure, np, old, mi, exp as prior, m
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from inspect import getclosurevars

out = prior.parent / "179-sectors"
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
color = getclosurevars(u).nonlocals["color"]
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
day, h = 13, 16.8
mu = (np.arange(128)[:, None] + 0.5) / 128
phi = (np.arange(360) + 0.5) * np.pi / 180
sector = 8 * np.searchsorted([0.25, 0.5], mu) + np.arange(360) // 45
w = m.position(day, h)
dot = mu * w[2] + np.sqrt(1 - mu**2) * (np.cos(phi) * w[0] + np.sin(phi) * w[1])
sector[dot > np.cos(np.radians(8))] = 24
rows = []
import sys

control = "--control" in sys.argv
for lag in [0, 1]:
    hour = h + 0.1 * lag
    beam = old.record("SkyIrradiance", day, round(hour, 1))[2]
    a = old.prev.sky(day, round(hour, 1), exclude=(beam > 100) != control)
    with patch.object(old.prev, "sky", return_value=a):
        u(h, day)
    sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
    sun.update()
    print(beam)
    for k in [-1, 12, 24] if control else [-1, *range(25)]:
        grid = a if k < 0 else a * (sector == k)
        color.values = mi.Float(grid.astype("f").ravel())
        for seed in [178, 179, 180, 181]:
            rows.append(
                [
                    lag,
                    k,
                    seed,
                    2 * np.mean(grid * mu),
                    *old.prev.meter(sc, 1048576, seed)[:, 1],
                ]
            )
    print(lag, flush=True)
np.savetxt(out / ("control.csv" if control else "sector.csv"), rows, delimiter=",")
