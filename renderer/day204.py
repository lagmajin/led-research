import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "204-zones"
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


import drjit as dr

a = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)
b = np.loadtxt(out.parent / "190-yaw/b0.csv", delimiter=",").reshape(-1, 2, 8)
fresh = np.loadtxt(out.parent / "199-seats/background.csv", delimiter=",").reshape(
    -1, 3, 2, 6
)
hits = np.loadtxt(out.parent / "203-footprint/hits.csv", delimiter=",").reshape(
    -1, 2, 2, 9
)
t = np.loadtxt(out.parent / "146-limb/timing.csv", delimiter=",")
sel = hits[:, 0, 0, 0].astype(int)
date = a[sel, 0, 0]
Y = np.array(
    [
        t[(t[:, 0] == d0) & (t[:, 1] == round(h * 60)), 4:6].reshape(2)
        for d0, h in a[sel, 0, :2]
    ]
)
bg = np.concatenate([b[sel, :, 5:7], fresh[sel, 0, :, 3:5]], 1).mean(1)
tau = (Y - bg) / (hits[:, :, 0, 2] * b[sel, 0, 4, None])
eta = 1.52
r0 = ((eta - 1) / (eta + 1)) ** 2
f0 = (1 - r0) / (1 + r0)


def regional(self, si, active=True):
    path = dr.rsqrt(1 - (1 - dr.square(si.wi.z)) / eta**2)
    scale = dr.select(si.p.y + si.p.z < 7, float(scales[0]), float(scales[1]))
    if angle == 3:
        scale = dr.select(
            inside(si.p.y, si.p.z), mi.Spectrum(scale), self.base.eval(si, active)
        )
    return mi.Spectrum(scale**path)


def inside(y, z):
    result = False
    for j in range(2):
        result = result | (
            (y >= lo[j, 0]) & (y <= hi[j, 0]) & (z >= lo[j, 1]) & (z <= hi[j, 1])
        )
    return result


old.prev.Absorption.eval = regional
for angle in [1, 2, 3]:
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
            target = np.median(tau[date != day], axis=0)
            if angle == 1:
                target[:] = target.mean()
            lo = hits[date != day, :, :, 5:7].min((0, 2))
            hi = hits[date != day, :, :, 7:9].max((0, 2))
            scales = np.minimum(1, np.sqrt(target) / f0)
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

                mu = abs(q[:, 0])
                ct = np.sqrt(1 - (1 - mu**2) / eta**2)
                r = 0.5 * (
                    ((mu - eta * ct) / (mu + eta * ct)) ** 2
                    + ((eta * mu - ct) / (eta * mu + ct)) ** 2
                )
                one = (1 - r) / (1 + r)
                bare = L @ y
                if angle == 3:
                    grid = np.linspace(mu.min(), mu.max(), 16)
                    g = (mu - grid[0]) / (grid[-1] - grid[0]) * 15
                    i = np.clip(g.astype(int), 0, 14)
                    table = np.array([m.trans(x) for x in grid])

                    def integrate(v):
                        data = L @ (v * y).T
                        return data[np.arange(n), i] * (1 - g + i) + data[
                            np.arange(n), i + 1
                        ] * (g - i)

                    original = integrate(table)
                    half = integrate(np.sqrt(table))
                for eye, normal in zip(d.eyes, d.normals):
                    e = np.tile(eye, (n, 1))
                    e += 0.008 * (
                        uv[:, 0, None] * np.array([-normal[1], normal[0], 0])
                        + uv[:, 1, None] * [0, 0, 1]
                    )
                    v = m.visibility(sc, q, e.T.copy())
                    tr = bare * one**2
                    count = np.zeros(n, int)
                    factor = np.ones(n)
                    for x in [0.047, 0.026]:
                        p = e + q * ((x - e[:, 0]) / q[:, 0])[:, None]
                        zone = (
                            inside(p[:, 1], p[:, 2]) if angle == 3 else np.ones(n, bool)
                        )
                        count += zone
                        factor *= np.where(
                            zone,
                            one
                            * scales[(p[:, 1] + p[:, 2] >= 7).astype(int)] ** (1 / ct),
                            1,
                        )
                    tr = bare * factor
                    if angle == 3:
                        tr = np.where(
                            count == 0,
                            original,
                            np.where(count == 1, half * factor, tr),
                        )
                    rows.append(
                        [
                            day,
                            h,
                            v.mean(),
                            np.mean(v * tr * np.maximum(0, q @ normal)),
                            *target,
                        ]
                    )
        np.savetxt(
            out / (f"b{angle}.csv" if meters else f"d{angle}.csv"), rows, delimiter=","
        )
        del sc, u
