from day169_render import setup, change, m, np, old, d, limb, mi, exp as prior
from day146 import aperture

exp = prior.parent / "171-yaw"
data = np.loadtxt(prior.parent / "145-disk/audit.csv", delimiter=",").reshape(-1, 3, 42)
n = 8192
uv = aperture(n)
L = limb(n)
cache = {}
angles = np.array([0, 5, 10, 13, 15, 20])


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
    q, trans = cache[day, h]

    rows = []
    for angle in angles:
        rad = np.deg2rad(angle)
        normal = np.array([np.sin(rad), -np.cos(rad), 0])
        e = np.tile(d.eyes[1], (n, 1))
        e += 0.008 * (
            uv[:, 0, None] * [np.cos(rad), np.sin(rad), 0] + uv[:, 1, None] * [0, 0, 1]
        )
        v = m.visibility(sc, q, e.T.copy())
        cosine = q @ normal
        assert cosine.min() > 0
        rows.append(
            [
                angle,
                v.mean(),
                np.mean(trans * v * cosine),
                np.mean(trans * v * cosine**2),
                *(trans * v @ q / n),
            ]
        )
    return rows


extra = np.loadtxt(exp.parent / "152-angular/extra.csv", delimiter=",")
keys = np.vstack([data[:, 0, :2], extra[:, :2]])
import sys

repeat = "--repeat" in sys.argv
if not repeat:
    sc, u = setup(0.08, False)
    u(16, 9)
    change(sc, 0)
    np.savetxt(
        exp / "direct.csv",
        np.vstack([direct(sc, int(day), h) for day, h in keys]),
        delimiter=",",
    )
    del sc, u
from day170 import configure
from lightlab import WEIGHTS

sc, u = setup(0.08, True)
change(sc, 0)
configure(sc, [0] * 3)
sensor = next(s for s in sc.sensors() if s.get_shape().id() == "meter1")
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
p = mi.traverse(sc)
rows = []
for angle in [0, 13] if repeat else angles:
    rad = np.deg2rad(angle)
    normal = np.array([np.sin(rad), -np.cos(rad), 0])
    e = d.eyes[1]
    p["meter1.to_world"] = d.T.look_at(
        origin=e, target=(normal + e).tolist(), up=[0, 0, 1]
    ) @ d.T.scale(0.008)
    p.update()
    assert np.allclose(
        np.array(sensor.get_shape().sample_position(0, mi.Point2f(0.5)).n).ravel(),
        normal,
        atol=1e-5,
    )
    for day, h in keys:
        day = int(day)
        u(h, day)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1e-7:
            sp = d.atmosphere(d.nm, m.position(day, h)[2], 0)[0]
        row = [angle, day, h]
        for power in [0, 50000]:
            sun["irradiance.values"] = mi.Float(
                np.maximum(1e-16, sp * power / (old.W @ sp))
            )
            sun.update()
            row.append(
                float(
                    np.asarray(
                        mi.render(
                            sc, sensor=sensor, spp=131072, seed=171 if repeat else 170
                        )
                    )[0, 0, 1]
                    * WEIGHTS[:, 1].sum()
                )
            )
        rows.append(row)
    np.savetxt(
        exp / ("repeat.csv" if repeat else "background.csv"), rows, delimiter=","
    )
    print(angle, flush=True)
