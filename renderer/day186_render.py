import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "186-rim"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
from sky_track import track

spots = np.loadtxt(out.parent / "183-center/spots.csv", delimiter=",")
xy = track(spots, np.loadtxt(out.parent / "184-track/peaks.csv", delimiter=","))
delta = xy - spots[:, 7:9]
shifts = {d: np.median(delta[spots[:, 1] != d], 0) for d in np.unique(spots[:, 1])}
peaks = np.loadtxt(out.parent / "184-track/peaks.csv", delimiter=",")
mu = (np.arange(128)[:, None] + 0.5) / 128
phi = np.deg2rad(np.arange(360) + 0.5 - 69)
pix = 360 * np.sqrt(1 - mu) * np.exp(1j * phi)
import sys

reuse = "--reuse" in sys.argv
reference = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",").reshape(
    -1, 2, 2, 8
)[:, 1]
rows = []
for row, x in zip(spots, xy):
    idx, day, h = int(row[0]), int(row[1]), row[2]
    center = [468, 350] + shifts[day]
    base = old.prev.sky(day, h, exclude=True, center=tuple(center))
    z = pix + complex(*shifts[day])
    az = np.angle(z, deg=True)
    for radius in [345, 350, 355, 360]:
        mask = (abs(z) >= radius) & (az >= 115) & (az <= 165)
        grid = np.where(
            mask, base[np.argmax(~mask, axis=0), np.arange(360)][None, :], base
        )
        norm = 2 * np.mean(grid * mu)
        if reuse and not mask.any():
            assert np.array_equal(grid, base)
            for ref in reference[reference[:, 0, 0] == idx][0]:
                rows.append([idx, radius, ref[2], 0, norm, *ref[5:]])
            continue
        with patch.object(old.prev, "sky", return_value=grid / norm):
            u(h, day)
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        for seed in [176, 177]:
            rows.append(
                [
                    idx,
                    radius,
                    seed,
                    mask.sum(),
                    norm,
                    *old.prev.meter(sc, 65536, seed)[:, 1],
                ]
            )
np.savetxt(out / ("reuse.csv" if reuse else "meter.csv"), rows, delimiter=",")
