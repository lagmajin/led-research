import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
import day169_render

out = prior.parent / "177-window"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
print(d.normals, flush=True)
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
    for day, h, lag in [
        (day, h, k)
        for day, h in keys
        if not meters or (day == 13 and h == 16.8)
        for k in range(-3, 4)
    ]:
        day = int(day)
        w = m.position(day, h + lag / 60)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1.0e-7:
            sp = d.atmosphere(d.nm, w[2], 0)[0]
        if meters:
            u(h, day)
            sun["to_world"] = d.T.look_at(
                origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1]
            )
            for power in [0, 50000]:
                sun["irradiance.values"] = mi.Float(
                    np.maximum(1e-16, sp * power / (old.W @ sp))
                )
                sun.update()
                for seed in [176, 177]:
                    rows.append(
                        [
                            day,
                            h,
                            lag,
                            power,
                            seed,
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
                    [day, h, lag, v.mean(), np.mean(v * tr * np.maximum(0, q @ normal))]
                )
    np.savetxt(
        out / ("background.csv" if meters else "direct.csv"), rows, delimiter=","
    )
    del sc, u
