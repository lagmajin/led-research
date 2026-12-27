from day169_render import setup, change, m, np, old, d, limb, mi, exp as prior
from day146 import aperture

exp = prior.parent / "170-offset"
data = np.loadtxt(prior.parent / "145-disk/audit.csv", delimiter=",").reshape(-1, 3, 42)
n = 8192
uv = aperture(n)
L = limb(n)
cache = {}
steps = np.arange(-20, 21, 5)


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
    vals = []
    for eye, normal in zip(d.eyes, d.normals):
        if not np.any(q @ normal > 0):
            vals.append(np.zeros(len(steps)))
            continue
        pts = np.tile(eye, (len(steps), n, 1))
        pts[:, :, int(bool(normal[0]))] += uv[:, 0] * 0.008
        pts[:, :, 2] += uv[:, 1] * 0.008
        pts[:, :, 1] += steps[:, None] / 1000
        v = m.visibility(
            sc, np.tile(q, (len(steps), 1)), pts.reshape(-1, 3).T.copy()
        ).reshape(len(steps), n)
        vals.append((v * (trans * np.maximum(0, q @ normal))).mean(1))
    return np.array(vals).T


def configure(sc, off, radius=0.008):
    p = mi.traverse(sc)
    for j, (e, normal) in enumerate(zip(d.eyes, d.normals)):
        point = np.array(e) + [0, off[j] / 1000, 0]
        p[f"meter{j}.to_world"] = d.T.look_at(
            origin=point.tolist(), target=(point + normal).tolist(), up=[0, 0, 1]
        ) @ d.T.scale(radius)
    p.update()
    for j, s in enumerate(sorted(sc.sensors(), key=lambda s: s.get_shape().id())):
        bbox = s.get_shape().bbox()
        assert np.allclose(
            np.array(bbox.center()).ravel(),
            np.array(d.eyes[j]) + [0, off[j] / 1000, 0],
            atol=1e-5,
        )
        assert abs(max(np.array(bbox.extents()).ravel()) - 2 * radius) < 1e-5


def background(sc, u, day, h, seed):
    u(h, day)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    beam = m.source(day, h)[1]
    val = []
    for power in [0, 50000]:
        sun["irradiance.values"] = mi.Float(
            np.maximum(1e-16, beam * power / max(old.W @ beam, 1e-7))
        )
        sun.update()
        val.extend(old.prev.meter(sc, 131072, seed)[:, 1])
    return val


if __name__ == "__main__":
    for mm in [0, 10]:
        sc, init = setup(0.08, False)
        init(16, 9)
        change(sc, mm)
        K = np.array([direct(sc, int(row[0]), row[1]) for row in data[:, 0]])
        np.savetxt(exp / f"k{mm}.csv", K.reshape(-1, 3), delimiter=",")
        print("direct", mm, flush=True)
        del sc, init
        sc, u = setup(0.08, True)
        change(sc, mm)
        rows = []
        for dy in [0] if not mm else [0, -20, -15, -10, -5, 5, 10, 15, 20]:
            configure(sc, [dy, dy, 0])
            for row in data[:, 0]:
                if dy and row[0] != 9:
                    continue
                rows.append(
                    [dy, *row[:2], *background(sc, u, int(row[0]), row[1], 170)]
                )
            print(mm, dy, flush=True)
            np.savetxt(exp / f"base{mm}.csv", rows, delimiter=",")
