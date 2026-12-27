"""Isolate paths visiting GreyTableTop by replacing its diffuse reflectance."""

from day146 import d, m, np, mi, old, out
from day147_fit import solve

dest = out.with_name("output153")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"


def read(key):
    return np.loadtxt(root / (key + ".csv"), delimiter=",")


v = np.vstack([read("152-angular/vectors"), read("152-angular/extra")[:, :15]])
cases = v[(v[:, 5] == 1) & (v[:, 9] == 1) & np.isin(v[:, 0], [9, 11, 13, 17])]
delta = float(np.median(solve()[2]) - 120)
rows = []
import sys

probe = "probe" in sys.argv
for gain in [0.25, 0.75] if probe else [0.0, 0.5, 1.0]:

    def modify(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        b = obj["GreyTableTop"]["bsdf"]["material"]
        b["reflectance"] = (
            0.0
            if gain == 0
            else d.sp(gain * np.fromstring(b["reflectance"]["values"], sep=","))
        )

    sc, u = m.p.prepare(
        4,
        True,
        suffix="desk153" + str(int(gain * 2)),
        customize=modify,
        source=m.source,
    )
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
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
            for seed in [142, 153]:
                rows.append(
                    [day, h, gain, power, seed, *old.prev.meter(sc, 262144, seed)[:, 1]]
                )
    np.savetxt(dest / ("probe.csv" if probe else "ablation.csv"), rows, delimiter=",")
    print(gain, len(rows), flush=True)
    del sc, u, sun
