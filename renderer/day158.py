"""Factorial knockout of outdoor surface groups, keeping their geometry."""

from day146 import d, m, np, mi, old, out
from day147_fit import solve

dest = out.with_name("output158")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"


def read(key):
    return np.loadtxt(root / (key + ".csv"), delimiter=",")


cases = [(9, 16.1), (11, 16), (13, 16), (17, 16), (7, 16.3)]
delta = float(np.median(solve()[2]) - 120)
groups = [
    ["Ground"],
    ["NeighboringBuilding", "frame", "sill", "bay0", "bay1", "bay2"],
    ["bark", "leaf0", "leaf1", "leaf2"],
]


def scene(mask, meters=True):
    def modify(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        for j, names in enumerate(groups):
            if not mask & (1 << j):
                for name in names:
                    obj[name]["bsdf"] = dict(type="diffuse", reflectance=0.0)

    return m.p.prepare(
        4, meters, suffix=f"out158{mask}", customize=modify, source=m.source
    )


if __name__ == "__main__":
    rows = []
    for mask in range(8):
        sc, u = scene(mask)
        sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
        for day, h in cases:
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
                        [
                            day,
                            h,
                            mask,
                            power,
                            seed,
                            *old.prev.meter(sc, 1048576, seed)[:, 1],
                        ]
                    )
        np.savetxt(dest / "outdoor.csv", rows, delimiter=",")
        print(mask, len(rows), flush=True)
        del sc, u, sun
