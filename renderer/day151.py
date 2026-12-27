"""One-factor seat-2 sweeps; same solar samples and spectrum within each record."""

from day146 import prepare, m, d, np, aperture, out, limb, data, old
from day147_fit import solve

dest = out.with_name("output151")
dest.mkdir(exist_ok=True)
n = 8192
L = limb(n)
e = np.tile(d.eyes[1], (n, 1))
e[:, [1 if d.normals[1][0] else 0, 2]] += aperture(n) * 0.008
width = float(np.median(solve()[2]) - 120)
print("seat", d.eyes[1], d.normals[1], width, flush=True)
rows = []
for dw in [0, -5, 5]:
    sc, u = prepare(width + dw)
    for day, h in data[1::3, :2]:
        day = int(day)
        w = m.position(day, h)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1e-7:
            sp = d.atmosphere(d.nm, w[2], 0)[0]
        y = sp * old.W / (old.W @ sp)
        times = np.arange(-180, 181, 15)
        q = np.stack([m.disk(m.position(day, h + sec / 3600), n) for sec in times])
        mu = abs(q[:, :, 0])
        grid = np.linspace(mu.min(), mu.max(), 32)
        dark = L @ np.array([m.trans(x) * y for x in grid]).T
        g = (mu - grid[0]) / (grid[-1] - grid[0]) * 31
        i = np.clip(g.astype(int), 0, 30)
        j = np.arange(n)
        k = (dark[j, i] * (1 + i - g) + dark[j, i + 1] * (g - i)) * np.maximum(
            q @ d.normals[1], 0
        )
        for dy in [0, -10, 10] if not dw else [0]:
            E = np.tile(e + [0, dy * 0.001, 0], (len(times), 1))
            v = m.visibility(sc, q.reshape(-1, 3), E.T.copy()).reshape(len(times), n)
            rows.extend(
                np.c_[
                    np.tile([day, h, dw, dy], (len(times), 1)),
                    times,
                    v.mean(1),
                    (v * k).mean(1),
                ]
            )
    print(dw, len(rows), flush=True)
    del sc, u
np.savetxt(dest / "sweep.csv", rows, delimiter=",", fmt="%.12g")
