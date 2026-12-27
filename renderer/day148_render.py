from day147_camera import camera, solve, d, mi, r
from day148_fetch import out, cases
from day146 import m
import numpy as np


def setup(meters=False, matte=False):
    delta = float(np.median(solve()[2]) - 120)

    def modify(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0]) @ T.scale([1, 1 + delta / 120, 1]) @ T.translate([0, 5.157, 0])
        )
        bs = obj["BlackScreenWindow"]["bsdf"]
        if matte:
            val = bs["material"]["reflectance"]["values"]
            bs["material"]["reflectance"] = d.sp(2 * np.fromstring(val, sep=","))
            return
        bs["material"] = dict(
            type="roughplastic",
            distribution="ggx",
            int_ior=1.32,
            ext_ior=1.0,
            alpha=0.12,
            diffuse_reflectance=bs["material"]["reflectance"],
        )

    return m.p.prepare(4, meters, suffix="screen148", customize=modify, source=m.source)


if __name__ == "__main__":
    import sys

    matte = "matte" in sys.argv
    b, z, down, uv = camera()
    r.out = out
    sc, u = setup(matte=matte)
    par = mi.traverse(sc.sensors()[0])
    par["to_world"] = mi.Transform4f(
        d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
    )
    par["x_fov"] = 110.0
    par.update()
    for day, h in cases:
        r.render(sc, u, day, h / 10, "matte" if matte else "ggx")
    del sc, u
    mc, u = setup(True, matte)
    sun = mi.traverse(next(e for e in mc.emitters() if e.id() == "sun"))
    rows = []
    for day, h in cases:
        u(h / 10, day)
        full = m.old.prev.meter(mc, 262144, 142)[:, 1]
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        S = m.old.prev.meter(mc, 262144, 142)[:, 1]
        rows.extend(np.c_[full, S])
    np.savetxt(out / ("matte_meter.csv" if matte else "meter.csv"), rows, delimiter=",")
