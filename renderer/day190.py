import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "190-yaw"
keys = []
for day, t, dni, *_ in archive:
    if 810 <= t <= 1014 and dni > 300:
        keys.append(
            [len(keys), day, t / 60, *solar(t / 60, date=f"2020-03-{int(day):02}")]
        )
from inspect import getclosurevars
from day143 import patches

oldm = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")
shift = np.median(oldm[:, 3:5], axis=0)
center = [468, 350] + shift
bands = patches()
from tempfile import TemporaryDirectory
from pathlib import Path

orig = np.array(d.normals)
for angle in [0, -5, 5]:
    c, z = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    d.normals = (orig @ np.array([[c, z, 0], [-z, c, 0], [0, 0, 1]])).tolist()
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
        for row in keys:
            idx, day, h = int(row[0]), int(row[1]), row[2]
            w = np.array(row[3:6])
            sp, diff = d.atmosphere(d.nm, w[2], 0)
            _, D, B = old.record("SkyIrradiance", day, h)
            sky_lux, beam = old.perez(
                w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
            )
            if meters:
                base = old.prev.sky(day, h, exclude=True, center=tuple(center))
                sun["to_world"] = d.T.look_at(
                    origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1]
                )
                sun["irradiance.values"] = mi.Float(
                    np.maximum(1e-16, sp * beam / (old.W @ sp))
                )
                sun.update()
                mode = 0
                grid = base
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
                    e += 0.008 * (
                        uv[:, 0, None] * np.array([-normal[1], normal[0], 0])
                        + uv[:, 1, None] * [0, 0, 1]
                    )
                    v = m.visibility(sc, q, e.T.copy())
                    rows.append(
                        [day, h, v.mean(), np.mean(v * tr * np.maximum(0, q @ normal))]
                    )
        np.savetxt(
            out / (f"b{angle}.csv" if meters else f"d{angle}.csv"), rows, delimiter=","
        )
        del sc, u
