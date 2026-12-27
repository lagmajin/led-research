"""Circular segment transmission and explicit GPU visibility."""

from day146 import m, d, np, out, limb, old, mi


dest = out.with_name("output155")
dest.mkdir(exist_ok=True)
n = 8192
L = limb(n)
rows = []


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

    cos = -q[:, 1]
    result = []
    assert np.all(8 + 6 * abs(q[:, 2]) / cos < 24)
    for mm in [-2, -3, -4, -5, -6, 4]:
        t = np.clip(1 - np.maximum(0, mm * q[:, 0]) / (8 * cos), -1, 1)
        trans = 1 - (np.arccos(t) - t * np.sqrt(1 - t * t)) / np.pi
        result.append(np.mean(trans * cos * k))
    return result


base = dest.parents[1] / "experiments/radiometry/152-angular"
v = np.vstack(
    [
        np.loadtxt(base / (key + ".csv"), delimiter=",")[:, :15]
        for key in ["vectors", "extra"]
    ]
)
np.savetxt(
    dest / "direct.csv", [moment(*x[:2]) for x in v if x[5] == x[9] == 1], delimiter=","
)
from day146 import aperture

p = np.array(d.eyes[1])
w = v[(v[:, 5] == 1) & (v[:, 9] == 1), 2:5]
N = 32768
e = np.tile(p, (N, 1))
e[:, [0, 2]] += aperture(N) * 0.008
for mm in [-2, -3, -4, -5, -6, 4]:
    T = d.T
    center = p + np.array([np.sign(mm) * 0.008, -abs(mm) * 0.0005, 0])
    sc = mi.load_dict(
        dict(
            type="scene",
            baffle=dict(
                type="rectangle",
                to_world=T.translate(center.tolist())
                @ T.rotate([0, 1, 0], 90)
                @ T.scale([0.024, 0.0005 * abs(mm), 1]),
            ),
        )
    )
    vals = []
    for q in w:
        ray = mi.Ray3f(mi.Point3f(e.T.copy()), mi.Vector3f(q))
        vals.append(np.asarray(~sc.ray_test(ray)).mean())
    rows.append(vals)
np.savetxt(dest / "visible.csv", rows, delimiter=",")
