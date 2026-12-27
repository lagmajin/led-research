import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import mi, setup, change, m, d, np, old, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "203-footprint"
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
a = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)
weather = np.loadtxt(out.parent / "191-cloud/weather.csv", delimiter=",").reshape(
    -1, 3, 6
)
stable = np.max(abs(weather[:, :, 2] / weather[:, 1, 2, None] - 1), 1) <= 0.1
panes = [next(x for x in sc.shapes() if x.id() == k) for k in ["pane1", "pane0"]]
np.savetxt(
    out / "geometry.csv",
    np.vstack(
        [
            d.eyes[:2],
            *[
                np.array(getattr(sh.bbox(), key)).ravel()
                for sh in panes
                for key in ["min", "max"]
            ],
        ]
    ),
    delimiter=",",
)
for row in keys:
    idx, day, h = row[:3]
    if not stable[idx] or not (a[idx, :2, 2] == 1).all():
        continue
    w = np.array(row[3:6])
    sp = d.atmosphere(d.nm, w[2], 0)[0]
    q = m.disk(w, n)
    y = sp * old.W / (old.W @ sp)
    grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
    dark = L @ np.array([m.trans(x) * y for x in grid]).T
    g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
    i = np.clip(g.astype(int), 0, 14)
    tr = dark[np.arange(n), i] * (1 - g + i) + dark[np.arange(n), i + 1] * (g - i)
    for eye, normal in zip(d.eyes[:2], d.normals[:2]):
        e = np.tile(eye, (n, 1))
        e += 0.008 * (
            uv[:, 0, None] * np.array([-normal[1], normal[0], 0])
            + uv[:, 1, None] * [0, 0, 1]
        )

        mu = np.maximum(0, q @ normal)

        v = mi.Vector3f(q.T.copy())
        ray = mi.Ray3f(mi.Point3f(e.T.copy()), v)
        bare = np.mean(mu * (L @ y))
        for j, pane in enumerate(panes):
            hit = sc.ray_intersect(ray)
            assert np.all(np.asarray(hit.shape == pane))
            pos = np.asarray(hit.p).T.copy()
            plane = np.array(pane.bbox().center()).ravel()[0]
            calc = e + q * ((plane - e[:, 0]) / q[:, 0])[:, None]
            rows.append(
                [
                    idx,
                    j,
                    bare,
                    np.mean(mu * tr),
                    abs(pos - calc).max(),
                    *pos[:, 1:].min(0),
                    *pos[:, 1:].max(0),
                ]
            )
            ray = hit.spawn_ray(v)
        assert not np.any(np.asarray(sc.ray_test(ray)))
np.savetxt(out / "hits.csv", rows, delimiter=",")
