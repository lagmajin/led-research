from pathlib import Path
import numpy as np
import trimesh as tm

base = Path(__file__).parent
out = base / "output143"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(143)
parts = {}


def add(key, v, f):
    parts.setdefault(key, []).append((v, f))


def sticks(a, b, r):
    n = len(a)
    d = b - a
    u = np.cross(d, [1.0, 0, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(d, u) / np.linalg.norm(d, axis=1)[:, None]
    ring = np.array([u, w, -u, -w]).transpose(1, 0, 2) * r
    add(
        "bark",
        np.concatenate([a[:, None] + ring, b[:, None] + ring * 0.65], 1).reshape(-1, 3),
        (
            np.arange(n)[:, None, None] * 8
            + np.array(
                [
                    [i, j, k]
                    for i in range(4)
                    for j, k in [((i + 1) % 4, i + 4), (i + 4, (i + 3) % 4 + 4)]
                ]
            )
        ).reshape(-1, 3),
    )


v = np.loadtxt(base / "output140/Trees.ply", skiprows=9, max_rows=633408).reshape(64, -1, 3)
assert np.allclose(np.ptp(v, axis=1), 16, atol=0.01)
c = (v.min(1) + v.max(1)) / 2
p = c - [0, 0, 7]
sticks(c * [1, 1, 0], p, 0.42)
for i, length in enumerate([5, 4, 2.6, 1.65, 1.1, 0.68]):
    p = p.repeat(5 if i == 0 else 3, axis=0)
    d = rng.normal(size=p.shape) + [0, 0, 1.9 if i == 0 else 0.6]
    if i:
        d += last.repeat(3, 0) * 0.9
    last = d / np.linalg.norm(d, axis=1)[:, None]
    b = p + length * last
    sticks(p, b, 0.22 * 0.54**i)
    p = b
p = p.repeat(6, axis=0)
for k in range(3):
    a = p + rng.normal(size=p.shape) * 0.45
    q = rng.normal(size=(len(p), 3, 3)) * 0.095
    add("leaf" + str(k), (a[:, None] + q).reshape(-1, 3), np.arange(q.size // 3).reshape(-1, 3))
m = tm.load(base / "output140/NeighboringBuilding.ply")
for facet in m.facets:
    n = m.face_normals[facet[0]]
    if abs(n[2]) > 0.01:
        continue
    a = m.triangles[facet].reshape(-1, 3)
    t = np.array([-n[1], n[0], 0])
    z = np.array([0, 0, 1])
    width = np.ptp(a @ t)
    scale = min(1, width / 3.2)
    if scale < 0.35:
        continue
    for x in np.arange(min(a @ t) + 0.35 * scale, max(a @ t) - 2.36 * scale, 3.4 * scale):
        for y in np.arange(min(a @ z) + 1, max(a @ z) - 1.8, 3.35):
            o = n * (a[0] @ n) + t * x + z * y
            if np.linalg.norm(o) > 320 or np.linalg.norm(o[:2]-[0,-3]) < 15:
                continue
            # Only place bays inside the original facade.
            pts = np.array([o, o + 2.35 * scale * t, o + 1.7 * z, o + 2.35 * scale * t + 1.7 * z])
            if not all(
                any(
                    np.min(
                        tm.triangles.points_to_barycentric(
                            m.triangles[facet], np.tile(pt, (len(facet), 1))
                        ),
                        axis=1,
                    )
                    > -1e-6
                )
                for pt in pts
            ):
                continue
            for side in [-1, 1]:
                for key, l, r, h, j, dep in [
                    ("frame", 0, 2.35, 0, 1.7, 0.04),
                    ("bay" + str(rng.integers(3)), 0.09, 2.26, 0.1, 1.61, 0.06),
                    ("frame", 1.12, 1.2, 0, 1.7, 0.08),
                    ("sill", -0.08, 2.43, -0.07, 0.05, 0.15),
                ]:
                    add(
                        key,
                        np.array(
                            [
                                o + t * u * scale + z * v + n * side * dep
                                for u, v in [(l, h), (r, h), (r, j), (l, j)]
                            ]
                        ),
                        np.array([[0, 1, 2], [0, 2, 3]]),
                    )
for k, items in parts.items():
    offset = 0
    faces = []
    for vertices, f in items:
        faces.append(f + offset)
        offset += len(vertices)
    print(k, offset, flush=True)
    tm.Trimesh(np.vstack([a for a, b in items]), np.vstack(faces), process=False).export(
        out / (k + ".ply")
    )
