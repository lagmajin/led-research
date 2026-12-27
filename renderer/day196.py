import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, m, d, np, old, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
out = out.parent / "196-response"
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
        vis = []
        for shift in [
            [0, 0, 0],
            [0, 0.02, 0],
            [0, -0.02, 0],
            [0, 0, 0.02],
            [0, 0, -0.02],
        ]:
            v = m.visibility(sc, q, (e + shift).T.copy())
            vis.append(np.mean(v * tr * mu))
        direct_checks = [
            np.mean(tr * mu**2 * (1 + (1 + k) * (1 - mu)))
            for k in [-1.0, 0.0, 0.5, 1.0]
        ]
        rows.append(
            [
                idx,
                *vis,
                np.mean(mu * tr),
                np.mean(mu * tr * (1 - mu)),
                np.mean(mu * tr * (1 - mu) ** 2),
                *direct_checks,
            ]
        )
np.savetxt(out / "moments.csv", rows, delimiter=",")
