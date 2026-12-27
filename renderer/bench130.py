"""Monochromatic plane tests. Emitting cards isolate the two Snell branches."""

import numpy as np
import json
from office_realistic import mi

mi.set_variant("cuda_ad_mono")
T = mi.ScalarTransform4f
from pathlib import Path

offsets = {}


def test(a, reflected, mu, scale=1.0, span=8.0):
    eta = 1.333
    film = dict(type="hdrfilm", width=64, height=64, pixel_format="luminance", rfilter=dict(type="box"))
    cam = T.look_at(
        origin=[0.2 * np.tan(np.deg2rad(a)), 0, 0.2], target=[0, 0, 0], up=[0, 1, 0]
    ) @ T.scale(0.001)
    light = T.translate([0, 0, 0.3 if reflected else -0.02 * scale]) @ T.scale(10)
    if reflected:
        light = light @ T.rotate([1, 0, 0], 180)
    scene = mi.load_dict(
        dict(
            type="scene",
            integrator=dict(type="volpath", max_depth=-1),
            sensor=dict(type="orthographic", to_world=cam, film=film),
            liquid=dict(
                type="rectangle",
                to_world=T.scale(span),
                bsdf=dict(type="dielectric", int_ior=eta, ext_ior=1.0),
                interior=dict(type="homogeneous", sigma_t=float(mu) / scale, albedo=0.0),
            ),
            card=dict(
                type="rectangle",
                to_world=light,
                emitter=dict(type="area", radiance=1.0 if reflected else eta**2),
            ),
        )
    )
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(0, 0, 0.1), mi.Vector3f(0, 0, -1)))
    delta = float((si.p.z - si.spawn_ray(mi.Vector3f(0, 0, -1)).o.z)[0])
    offsets[str(span)] = delta
    return [
        float(np.array(mi.render(scene, spp=128, seed=4910 + j)).mean(dtype=float)) for j in range(8)
    ]


if __name__ == "__main__":
    d = {}
    for a in [0, 45, 70, 80]:
        for tag, mu in [("R", 0), ("T", 0), ("blue", 172), ("red", 17)]:
            y = test(a, tag == "R", mu)
            print(a, tag, np.mean(y), np.std(y, ddof=1) / np.sqrt(8), flush=True)
            d[f"{a}-{tag}"] = y
    for scale in (0.1, 10.0, 100.0):
        for a in (0, 70):
            for tag, mu in [("blue", 172), ("red", 17)]:
                y = test(a, False, mu, scale)
                d[f"{a}-{tag}-{scale}"] = y
                print(scale, a, tag, np.mean(y), flush=True)
    for span in (0.05, 0.5, 2.0, 16.0):
        for a in (0, 70):
            for tag, mu in [("blue", 172), ("red", 17)]:
                d[f"{a}-{tag}-span{span}"] = test(a, False, mu, span=span)
    d["offsets"] = offsets
    (Path(__file__).parent / "output128" / "bench130.json").write_text(json.dumps(d, indent=2))
