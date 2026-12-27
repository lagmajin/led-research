import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "191-cloud"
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

from day140_fetch import root

raw = {
    r[:16]: list(map(float, r.split(",")[1:3]))
    for r in next(root.glob("Data/Measurements/SkyIrradiance/Raw_csv-txt/DL_NL*.csv"))
    .read_text()
    .splitlines()[1:]
}
weather = []
for i, day, h, *w in keys:
    dew = old.record("DewPointTemperature", int(day), h)[0]
    for dt in [-1, 0, 1]:
        t = round(h * 60) + dt
        B, D = raw[f"{int(day):02}/03/2020 {t // 60:02}:{t % 60:02}"]
        weather.append([i, dt, B, D, *old.perez(w[2], D, max(0, B), dew)])
np.savetxt(out / "weather.csv", weather, delimiter=",")
orig = np.array(d.normals)
for angle in [0]:
    c, z = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    d.normals = (orig @ np.array([[c, z, 0], [-z, c, 0], [0, 0, 1]])).tolist()
    for offset in [0, -1, 1, 2]:
        meters = offset in [0, 2]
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
            w = solar(h + (0 if meters else offset) / 60, date=f"2020-03-{day:02}")
            sp, diff = d.atmosphere(d.nm, w[2], 0)
            _, D, B = old.record("SkyIrradiance", day, h)
            sky_lux, beam = old.perez(
                w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
            )
            if meters:
                if offset == 2:
                    beam = 0.25 * beam + 0.75 * weather[3 * idx + 2][-1]
                base = old.prev.sky(day, h, exclude=True, center=tuple(center))
                sun["to_world"] = d.T.look_at(
                    origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1]
                )
                sun["irradiance.values"] = mi.Float(
                    np.maximum(1e-16, sp * (0 if offset == 0 else beam) / (old.W @ sp))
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
            out / (f"b{offset}.csv" if meters else f"d{offset}.csv"),
            rows,
            delimiter=",",
        )
        del sc, u
