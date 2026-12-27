import day146 as lab
from day147_fit import solve, path
from day146 import m, mi, d, old, np


def run():
    b, c, width, mount, *_ = solve()
    delta = float(np.median(width) - 120)
    original = d.eyes[0]
    for key, eye in [("width", original), ("mount", mount.tolist())]:
        d.eyes[0] = eye
        lab.run(cases=[(key, delta, False)], target=path)
        coef = np.loadtxt(path / (key + ".csv"))
        mc, update = lab.prepare(delta, meters=True)
        sun = mi.traverse(next(e for e in mc.emitters() if e.id() == "sun"))
        rows = []
        for i, row in enumerate(lab.data[::3]):
            day, h = int(row[0]), row[1]
            update(h, day)
            sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
            sun.update()
            S = old.prev.meter(mc, 262144, 142)[:, 1]
            beam = m.source(day, h)[1]
            if old.W @ beam < 1.0e-7:
                beam = d.atmosphere(d.nm, m.position(day, h)[2], 0)[0]
            sun["irradiance.values"] = mi.Float(beam * 50000 / (old.W @ beam))
            sun.update()
            F = old.prev.meter(mc, 262144, 142)[:, 1]
            rows.extend(np.c_[S, F])
        np.savetxt(path / (key + "_indirect.csv"), rows, delimiter=",")
        del mc, update
    d.eyes[0] = original


if __name__ == "__main__":
    run()
