import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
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

for meters in [False, True]:
    sc, u = setup(0.08, meters)
    with TemporaryDirectory() as temp:
        day169_render.exp = Path(temp)
        change(sc, 0)
    if meters:
        configure(sc, [0] * 3)
        sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    else:
        u(16, 9)
    rows = []
    for row, x in zip(keys, xy):
        idx, day, h = int(row[0]), int(row[1]), row[2]
        w = row[3:6]
        sp, diff = d.atmosphere(d.nm, w[2], 0)
        _, D, B = old.record("SkyIrradiance", day, h)
        sky_lux, beam = old.perez(
            w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
        )
        if meters:
            v = peaks[
                (peaks[:, 0] == idx)
                & (peaks[:, 1] == 0.6)
                & (np.linalg.norm(peaks[:, 2:4] - x, axis=1) > 20)
                & (peaks[:, 4] >= 10)
            ]
            base = old.prev.sky(day, h, exclude=True, center=tuple(center))
            sun["to_world"] = d.T.look_at(
                origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1]
            )
            sun["irradiance.values"] = mi.Float(
                np.maximum(1e-16, sp * beam / (old.W @ sp))
            )
            sun.update()
            for mode in range(1 + int(len(v) > 0)):
                grid = base
                if mode:
                    mask = abs(pix - complex(*(v[0, 2:4] - center))) < 18
                    grid = np.where(
                        mask,
                        np.nanmedian(np.where(mask, np.nan, base), axis=1)[:, None],
                        base,
                    )
                    grid /= 2 * np.mean(grid * mu)
                getclosurevars(u).nonlocals["color"].set(grid, diff, bands)
                sky = mi.traverse(
                    next(e for e in sc.emitters() if e.id() == "sky").nested
                )
                sky["radiance.values"] = mi.Float(
                    diff * sky_lux / (np.pi * (old.W @ diff))
                )
                sky.update()
                for seed in [187, 188]:
                    rows.append(
                        [
                            idx,
                            mode,
                            seed,
                            sky_lux,
                            beam,
                            *old.prev.meter(sc, 65536, seed)[:, 1],
                        ]
                    )
        else:
            q = m.disk(w, n)
            y = sp * old.W / (old.W @ sp)
            grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
            dark = L @ np.array([m.trans(x) * y for x in grid]).T
            g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
            i = np.clip(g.astype(int), 0, 14)
            tr = dark[np.arange(n), i] * (1 - g + i) + dark[np.arange(n), i + 1] * (
                g - i
            )
            for eye, normal in zip(d.eyes, d.normals):
                e = np.tile(eye, (n, 1))
                e[:, [1 if normal[0] else 0, 2]] += uv * 0.008
                v = m.visibility(sc, q, e.T.copy())
                rows.append(
                    [day, h, v.mean(), np.mean(v * tr * np.maximum(0, q @ normal))]
                )
    np.savetxt(
        out / ("background.csv" if meters else "direct.csv"), rows, delimiter=","
    )
    del sc, u
