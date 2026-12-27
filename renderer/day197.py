import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import mi, configure, setup, change, m, d, np, old, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "197-allpaths"
keys = []
for day, t, dni, *_ in archive:
    if 810 <= t <= 1014 and dni > 300:
        keys.append(
            [len(keys), day, t / 60, *solar(t / 60, date=f"2020-03-{int(day):02}")]
        )

from tempfile import TemporaryDirectory
from pathlib import Path

sc, u = setup(0.08, False)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
u(16, 9)
rows = []
for row in keys:
    idx, day, h = row[:3]
    w = np.array(row[3:6])
    sp = d.atmosphere(d.nm, w[2], 0)[0]
    q = m.disk(w, n)
    y = sp * old.W / (old.W @ sp)
    grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
    dark = L @ np.array([m.trans(x) * y for x in grid]).T
    g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
    i = np.clip(g.astype(int), 0, 14)
    tr = dark[np.arange(n), i] * (1 - g + i) + dark[np.arange(n), i + 1] * (g - i)
    for eye, normal in zip(d.eyes, d.normals):
        e = np.tile(eye, (n, 1))
        e += 0.008 * (
            uv[:, 0, None] * np.array([-normal[1], normal[0], 0])
            + uv[:, 1, None] * [0, 0, 1]
        )

        mu = np.maximum(0, q @ normal)
        v = m.visibility(sc, q, e.T.copy())
        rows.append([idx, *[np.mean(v * tr * mu * (1 - mu) ** j) for j in range(3)]])
np.savetxt(out / "direct.csv", rows, delimiter=",")
del sc, u
from inspect import getclosurevars
from day143 import patches

oldm = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")
shift = np.median(oldm[:, 3:5], axis=0)
center = [468, 350] + shift
bands = patches()

import drjit as dr
from lightlab import WEIGHTS

k = 0.3379763409528414


class Response(mi.SamplingIntegrator):
    def __init__(self, normal):
        super().__init__(mi.Properties())
        self.identity = False
        self.normal = mi.Vector3f(normal)

    def sample(self, scene, sampler, ray, medium=None, active=True):
        L, valid, *_ = scene.integrator().sample(scene, sampler, ray, medium, active)
        mu = dr.clip(dr.dot(ray.d, self.normal), 0, 1)
        if self.identity:
            return L, valid
        return L * mu * (1 + (1 + k) * (1 - mu)), valid


sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
sensors = sorted(sc.sensors(), key=lambda x: x.get_shape().id())
integrators = [Response(normal) for normal in d.normals]
rows = []
for row in keys:
    idx, day, h = int(row[0]), int(row[1]), row[2]
    w = np.array(row[3:6])
    sp, diff = d.atmosphere(d.nm, w[2], 0)
    _, D, B = old.record("SkyIrradiance", day, h)
    sky_lux, beam = old.perez(
        w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
    )
    base = old.prev.sky(day, h, exclude=True, center=tuple(center))
    sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1])
    sun["irradiance.values"] = mi.Float(np.maximum(1e-16, sp * beam / (old.W @ sp)))
    sun.update()

    grid = base
    getclosurevars(u).nonlocals["color"].set(grid, diff, bands)
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    sky["radiance.values"] = mi.Float(diff * sky_lux / (np.pi * (old.W @ diff)))
    sky.update()

    if idx == 0:
        for ig, sensor in zip(integrators, sensors):
            ig.identity = True

            def value(i):
                return np.asarray(
                    mi.render(sc, integrator=i, sensor=sensor, spp=65536, seed=187)
                )[0, 0, 1]

            np.testing.assert_allclose(value(ig), value(sc.integrator()), rtol=1e-5)
            ig.identity = False
    for mode in [1, 0]:
        if mode == 0:
            sun["irradiance.values"] = mi.Float(np.full_like(sp, 1e-16))
            sun.update()
        for seed in [187, 188]:
            vals = [
                np.asarray(
                    mi.render(sc, integrator=ig, sensor=sensor, spp=65536, seed=seed)
                )[0, 0, 1]
                * WEIGHTS[:, 1].sum()
                for ig, sensor in zip(integrators, sensors)
            ]
            rows.append([idx, mode, seed, *vals])
np.savetxt(out / "background.csv", rows, delimiter=",")
