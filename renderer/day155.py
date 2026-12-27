"""Matched aperture and one-sided black baffle for seat 2."""

from day146 import d, m, np, mi, old, out
from day147_fit import solve
from lightlab import WEIGHTS

dest = out.with_name("output155")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"


def read(key):
    return np.loadtxt(root / (key + ".csv"), delimiter=",")


v = np.vstack([read("152-angular/vectors"), read("152-angular/extra")[:, :15]])
cases = v[(v[:, 5] == 1) & (v[:, 9] == 1)]
delta = float(np.median(solve()[2]) - 120)
rows = []
p = np.array(d.eyes[1])
normal = np.array(d.normals[1])
for mm in [-2, -3, -4, -5, -6, 4]:

    def modify(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        obj["meter1"]["to_world"] = T.look_at(
            origin=p.tolist(), target=(p + normal).tolist(), up=[0, 0, 1]
        ) @ T.scale(0.008)
        center = p + np.array([np.sign(mm) * 0.008, -abs(mm) * 0.0005, 0])
        obj["baffle"] = dict(
            type="rectangle",
            to_world=T.translate(center.tolist())
            @ T.rotate([0, 1, 0], 90)
            @ T.scale([0.024, 0.0005 * abs(mm), 1]),
            bsdf=dict(type="diffuse", reflectance=0.0),
        )

    sc, u = m.p.prepare(
        4,
        True,
        suffix="side155" + str(mm + 6),
        customize=modify,
        source=m.source,
    )
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    meter = next(x for x in sc.sensors() if x.get_shape().id() == "meter1")
    for day, h in cases[:, :2]:
        day = int(day)
        u(h, day)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1e-7:
            sp = d.atmosphere(d.nm, m.position(day, h)[2], 0)[0]
        for power in [0, 50000]:
            sun["irradiance.values"] = mi.Float(
                np.maximum(1e-16, sp * power / (old.W @ sp))
            )
            sun.update()
            for seed in [142, 154]:
                xyz = np.asarray(mi.render(sc, sensor=meter, spp=262144, seed=seed))[
                    0, 0
                ]
                rows.append([day, h, mm, power, seed, xyz[1] * WEIGHTS[:, 1].sum()])
    np.savetxt(dest / "side.csv", rows, delimiter=",")
    print(mm, len(rows), flush=True)
    del sc, u, sun, meter
