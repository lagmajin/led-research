"""Projected flux vector for a fixed circular aperture."""

from day146 import prepare, m, d, np, aperture, out, limb, data, old
from day147_fit import solve

dest = out.with_name("output152")
dest.mkdir(exist_ok=True)
n = 8192
L = limb(n)
uv = aperture(n) * 0.008
sc, init = prepare(float(np.median(solve()[2]) - 120))
init(16, 9)
rows = []
yaw = np.radians(np.arange(-25, 26))
normals = np.c_[np.sin(yaw), -np.cos(yaw), yaw * 0]


def moment(day, h):
    day = int(day)
    w = m.position(day, h)
    sp = m.source(day, h)[1]
    if old.W @ sp < 1e-7:
        sp = d.atmosphere(d.nm, w[2], 0)[0]
    y = sp * old.W / (old.W @ sp)
    q = m.disk(w, n)
    mu = abs(q[:, 0])
    grid = np.linspace(mu.min(), mu.max(), 16)
    dark = L @ np.array([m.trans(x) * y for x in grid]).T
    g = (mu - grid[0]) / (grid[-1] - grid[0]) * 15
    i = np.clip(g.astype(int), 0, 14)
    j = np.arange(n)
    k = dark[j, i] * (1 + i - g) + dark[j, i + 1] * (g - i)
    row = [day, h, *w]
    for idx in [0, 1]:
        e = np.tile(d.eyes[idx], (n, 1))
        e[:, [1 - idx, 2]] += uv
        v = m.visibility(sc, q, e.T.copy())
        f = (k * v) @ q / n
        row.extend([v.mean(), *f])
    dot = q @ normals.T
    explicit = ((k * v) @ np.maximum(dot, 0)) / n
    row.extend([dot.min(), abs(explicit - normals @ f).max()])
    return row


from day152_fetch import items
from day146 import mi

np.savetxt(
    dest / "vectors.csv", [moment(day, h) for day, h in data[::3, :2]], delimiter=","
)
mc, update = prepare(float(np.median(solve()[2]) - 120), meters=True)
sun = mi.traverse(next(e for e in mc.emitters() if e.id() == "sun"))
for name, _ in sorted(items()):
    if not name.endswith(".hdr"):
        continue
    fields = name.split("/")[-1].split("_")
    day = int(fields[3][-2:])
    H, M, S = map(int, fields[4].split(".")[0].split("-"))
    sec = 3600 * H + 60 * M + S
    h = round(sec / 360) / 10
    update(h, day)
    sp = m.source(day, h)[1]
    if old.W @ sp < 1e-7:
        sp = d.atmosphere(d.nm, m.position(day, h)[2], 0)[0]
    sun["irradiance.values"] = mi.Float(sp * 50000 / (old.W @ sp))
    sun.update()
    F = old.prev.meter(mc, 262144, 142)[:, 1]
    sun["irradiance.values"] = mi.Float(np.full(401, 1.0e-16))
    sun.update()
    sky = old.prev.meter(mc, 262144, 142)[:, 1]
    rows.append(
        [
            *moment(day, h),
            m.minutes(day, h)[3, 1],
            *sky,
            *F,
            sec - h * 3600,
            int("XXX" in name),
        ]
    )
    print(day, h, flush=True)
np.savetxt(dest / "extra.csv", rows, delimiter=",")
