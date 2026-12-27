import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import mi, configure, setup, change, d, np, old, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "201-angle"
keys = []
for day, t, dni, *_ in archive:
    if 810 <= t <= 1014 and dni > 300:
        keys.append(
            [len(keys), day, t / 60, *solar(t / 60, date=f"2020-03-{int(day):02}")]
        )

from tempfile import TemporaryDirectory
from pathlib import Path

from inspect import getclosurevars
from day143 import patches

oldm = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")
shift = np.median(oldm[:, 3:5], axis=0)
center = [468, 350] + shift
bands = patches()

import drjit as dr
from lightlab import WEIGHTS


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
        return L * (1 - mu) ** self.order, valid


sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
sensors = sorted(sc.sensors(), key=lambda x: x.get_shape().id())
integrators = [Response(normal) for normal in d.normals]
rows = []
vis = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)[
    :, 1, 2
]
for row in keys:
    idx, day, h = int(row[0]), int(row[1]), row[2]
    if vis[idx] != 1:
        continue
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

    for solar_on in [1, 0]:
        if not solar_on:
            sun["irradiance.values"] = mi.Float(np.full_like(sp, 1e-16))
            sun.update()
        for order in range(3):
            ig = integrators[1]
            ig.order = order
            ig.identity = order == 0
            for seed in [2011, 2012, 2013, 2014]:
                spp = 524288
                val = (
                    np.asarray(
                        mi.render(
                            sc, integrator=ig, sensor=sensors[1], spp=spp, seed=seed
                        )
                    )[0, 0, 1]
                    * WEIGHTS[:, 1].sum()
                )
                rows.append([idx, solar_on, order, seed, spp, val])
np.savetxt(out / "split.csv", rows, delimiter=",")
