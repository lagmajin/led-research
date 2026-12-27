import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day169_render import setup, change, m, np, old, d, limb, mi, exp as prior
from day146 import aperture

exp = prior.parent / "172-response"
data = np.loadtxt(prior.parent / "145-disk/audit.csv", delimiter=",").reshape(-1, 3, 42)
import sys

fine = "--fine" in sys.argv
n = 131072 if fine else 8192
uv = aperture(n)
L = limb(n)
cache = {}


def direct(sc, day, h):
    if (day, h) not in cache:
        w = m.position(day, h)
        q = m.disk(w, n)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1.0e-7:
            sp = d.atmosphere(d.nm, w[2], 0)[0]
        y = sp * old.W / (old.W @ sp)
        grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
        T = np.array([m.trans(x) * y for x in grid])
        dark = L @ T.T
        pos = np.linspace(0, n - 1, n, dtype=int)
        g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
        i = np.clip(g.astype(int), 0, 14)
        trans = dark[pos, i] * (1 - g + i) + dark[pos, i + 1] * (g - i)

        cache[day, h] = (q, trans)
    q, trans = cache.pop((day, h))

    eye = np.tile(d.eyes[1], (n, 1))
    eye[:, [0, 2]] += uv * 0.008
    v = m.visibility(sc, q, eye.T.copy())
    if fine and day == 13 and h == 15.9:
        t = 3 / (-8 * q[:, 1])
        ok = (uv[:, 0] + t * q[:, 0]) ** 2 + (uv[:, 1] + t * q[:, 2]) ** 2 <= 1
        masks = []
        for mask in [np.ones(n, dtype=bool), v, ok, v & ok]:
            masks.append(
                np.histogram2d(
                    uv[mask, 1], uv[mask, 0], bins=100, range=[[-1, 1], [-1, 1]]
                )[0]
            )
        Path(__file__).with_name("output172").mkdir(exist_ok=True)
        np.save((Path(__file__).with_name("output172") / "aperture172.npy"), masks)
    return reduce(q.T, uv.T, trans * v * (-q[:, 1]) / n)


def reduce(q, xy, energy):
    mu = -q[1]
    assert np.all(mu > 0)
    u, v = xy
    vals = [energy.sum()]
    for power in [0.25, 0.5, 0.75, 1.0]:
        vals.append(energy @ mu**power)
    for depth in [1, 2, 3, 4]:
        t = depth / (8 * mu)
        passed = (u + t * q[0]) ** 2 + (v + t * q[2]) ** 2 <= 1
        vals.append(energy @ passed)
    for depth in [1, 2, 3, 4]:
        x = np.minimum(1, depth * np.sqrt(np.maximum(0, 1 - mu**2)) / (16 * mu))
        vals.append(energy @ (2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x * x))))
    return vals


extra = np.loadtxt(exp.parent / "152-angular/extra.csv", delimiter=",")
keys = np.vstack([data[:, 0, :2], extra[:, :2]])

repeat = "--repeat" in sys.argv
if not repeat:
    sc, u = setup(0.08, False)
    u(16, 9)
    change(sc, 0)
    np.savetxt(
        exp / ("fine.csv" if fine else "direct.csv"),
        np.array([direct(sc, int(day), h) for day, h in keys]),
        delimiter=",",
    )
    del sc, u
    if fine:
        sys.exit(0)
from day170 import configure
from lightlab import WEIGHTS

sc, u = setup(0.08, True)
change(sc, 0)
configure(sc, [0] * 3)
sensor = next(s for s in sc.sensors() if s.get_shape().id() == "meter1")
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))

rows = []
for day, h in keys:
    day = int(day)
    u(h, day)
    sp = m.source(day, h)[1]
    if old.W @ sp < 1e-7:
        sp = d.atmosphere(d.nm, m.position(day, h)[2], 0)[0]
    for power in [0, 50000]:
        sun["irradiance.values"] = mi.Float(
            np.maximum(1e-16, sp * power / (old.W @ sp))
        )
        sun.update()
        sampler = mi.load_dict(dict(type="independent"))
        sampler.seed(173 if repeat else 172, 131072)
        ray, wt = sensor.sample_ray(
            0, sampler.next_1d(), sampler.next_2d(), sampler.next_2d()
        )
        L = sc.integrator().sample(sc, sampler, ray)[0]
        y = (
            np.asarray(mi.spectrum_to_xyz(wt * L, ray.wavelengths)[1]).astype(float)
            * WEIGHTS[:, 1].sum()
            / 131072
        )
        xy = (np.asarray(ray.o).astype(float) - np.array(d.eyes[1])[:, None])[
            [0, 2]
        ] / 0.008
        q = np.asarray(ray.d).astype(float)
        assert np.max(np.linalg.norm(xy, axis=0)) < 1.001
        rows.append([day, h, power, *reduce(q, xy, y)])
    if len(rows) % 40 == 2:
        print(rows[-1][:5], flush=True)
np.savetxt(exp / ("repeat.csv" if repeat else "background.csv"), rows, delimiter=",")
