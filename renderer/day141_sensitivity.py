"""Stress-test undocumented sky-camera orientation and sun exclusion."""

import day141 as d
import numpy as np

original = d.sky
sc, update = d.prepare("sensitivity")
rows = []
for rot, cone in [(-69, 8), (-64, 8), (-74, 8), (-69, 5), (-69, 12)]:
    for h in [9, 12, 14]:
        d.sky = lambda day, h: original(day, h, rot, cone)
        update(12, h)
        a = d.meter(sc, 524288)
        rows.append([rot, cone, h, *a[:, 1]])
np.savetxt(
    d.out / "sensitivity.csv", rows, delimiter=",", fmt="%.9g", header="rotation,cap,hour,lx1,lx2,lx3"
)
