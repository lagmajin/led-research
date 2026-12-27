from day146 import prepare, m, d, mi, np, aperture, out
from day147_fit import solve

sc, _ = prepare(float(np.median(solve()[2]) - 120))
n = 8192
e = np.tile(d.eyes[1], (n, 1))
e[:, [1 if d.normals[1][0] else 0, 2]] += aperture(n) * 0.008
rows = []
for sec in range(-60, 361, 15):
    q = m.disk(m.position(17, 15.8 + sec / 3600), n)
    v = m.visibility(sc, q, e.T.copy())
    rows.append([sec, v.mean()])
    if not sec:
        ray = mi.Ray3f(mi.Point3f(e.T.copy()), mi.Vector3f(q.T.copy()))
        for _ in range(3):
            hit = sc.ray_intersect(ray)
            for shape in sc.shapes():
                count = np.count_nonzero(np.asarray(hit.shape == shape))
                if count:
                    print(shape.id(), count)
            ray = hit.spawn_ray(ray.d)
print(rows[::4])
np.savetxt(out.with_name("output150") / "visibility.csv", rows, delimiter=",")
