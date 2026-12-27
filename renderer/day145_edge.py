"""Measure sensitivity to lateral placement of the sensor near the shade."""

from day145 import *

sc, _ = prepare(False)
rows = []
for day, h, i in [(17, 15.8, 0), (9, 16, 1), (3, 16.1, 1), (13, 15.9, 1)]:
    q = disk(position(day, h), 4096)
    eye = np.array(d.eyes[i])
    hit = sc.ray_intersect(mi.Ray3f(mi.Point3f(eye), mi.Vector3f(q.T.copy())))
    shade = next(s for s in sc.shapes() if s.id() == "WhiteWindowShading")
    blocked = np.mean(np.asarray(hit.shape == shade))
    visible = [visibility(sc, q, eye + [0, y, 0]).mean() for y in [-0.01, 0, 0.01]]
    rows.append([day, h, i + 1, blocked, *visible])
np.savetxt(out / "edge.csv", rows, delimiter=",", header="day,h,desk,shade,minus_cm,nominal,plus_cm")
