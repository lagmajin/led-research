import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, d, np, old, mi, exp as prior
import day169_render

out = prior.parent / "188-series"
from sky_track import track
from inspect import getclosurevars
from day143 import patches

keys = np.loadtxt(out / "keys.csv", delimiter=",")
peaks = np.loadtxt(out / "peaks.csv", delimiter=",")
xy = track(keys[:, :3], peaks[peaks[:, 1] >= 0.6])
oldm = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")
shift = np.median(oldm[:, 3:5], axis=0)
center = [468, 350] + shift
mu = (np.arange(128)[:, None] + 0.5) / 128
phi = np.deg2rad(np.arange(360) + 0.5 - 69)
pix = 360 * np.sqrt(1 - mu) * np.exp(1j * phi)
bands = patches()
from tempfile import TemporaryDirectory
from pathlib import Path


pe = np.loadtxt(out / "all.csv", delimiter=",")
meters = True
sc, u = setup(0.08, meters)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
rows = []
for row, x in zip(keys, xy):
    idx, day, h = int(row[0]), int(row[1]), row[2]
    w = row[3:6]
    sp, diff = d.atmosphere(d.nm, w[2], 0)
    _, D, B = old.record("SkyIrradiance", day, h)
    sky_lux, beam = old.perez(
        w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
    )

    axis = (x - center) / np.linalg.norm(x - center)
    pts = pe[(pe[:, 0] == idx) & (pe[:, 1] == 0.4) & (pe[:, 4] >= 10), 2:4] - center
    rad = pts @ axis
    sel = (np.linalg.norm(pts - (x - center), axis=1) > 20) & (
        np.linalg.norm(pts - rad[:, None] * axis, axis=1) < 15
    )
    masks = np.zeros((2, *pix.shape), bool)
    for pt, r in zip(pts[sel], rad[sel]):
        masks[int(r < 0)] |= abs(pix - complex(*pt)) < 18
    assert not (masks[0] & masks[1]).any()
    base = old.prev.sky(day, h, exclude=True, center=tuple(center))

    sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1])
    sun["irradiance.values"] = mi.Float(np.maximum(1e-16, sp * beam / (old.W @ sp)))
    sun.update()
    union = masks.any(0)
    med = np.nanmedian(np.where(union, np.nan, base), axis=1)[:, None]
    for mode, mask in enumerate([*masks, union], 1):
        if not mask.any() or (mode == 3 and not masks.any((1, 2)).all()):
            continue
        grid = np.where(mask, med, base)
        norm = 2 * np.mean(grid * mu)
        grid /= norm
        getclosurevars(u).nonlocals["color"].set(grid, diff, bands)
        sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
        sky["radiance.values"] = mi.Float(diff * sky_lux / (np.pi * (old.W @ diff)))
        sky.update()
        for seed in [187, 188]:
            rows.append(
                [
                    idx,
                    mode,
                    seed,
                    mask.sum(),
                    norm,
                    *old.prev.meter(sc, 65536, seed)[:, 1],
                ]
            )
np.savetxt(out.parent / "189-sides/meter.csv", rows, delimiter=",")
