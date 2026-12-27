import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "183-center"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
spots = np.loadtxt(out / "spots.csv", delimiter=",")
import sys

tight = "--tight" in sys.argv
alt = "--alt" in sys.argv or tight
rows = []
for row in spots:
    idx, day = int(row[0]), int(row[1])
    h = row[2]
    other = spots[spots[:, 1] != day]
    offset = np.median(
        (other[:, 19:21] if tight else other[:, 10:12] if alt else other[:, 13:15])
        - other[:, 7:9],
        axis=0,
    )
    for k in [1, 2] if alt else range(3):
        center = [468, 350] + offset
        if k == 2:
            base = old.prev.sky(day, h, exclude=True, center=tuple(center))
        else:
            base = old.prev.sky(
                day,
                h,
                exclude=True,
                center=tuple(center) if k == 1 else (468, 350),
                acceptance_model=lambda a: (a < np.deg2rad(2.5)).astype(float),
            )
        with patch.object(old.prev, "sky", return_value=base):
            u(h, day)
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        for seed in [176, 177]:
            rows.append([idx, k, seed, *offset, *old.prev.meter(sc, 65536, seed)[:, 1]])
np.savetxt(
    out / ("tight.csv" if tight else "alt.csv" if alt else "meter.csv"),
    rows,
    delimiter=",",
)
