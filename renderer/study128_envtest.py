"""Estimate the actual irradiance of an unoccluded matte coupon under spectral IBL."""

from candle128 import mi, T, panorama, folder, ref, office_light
import json
import numpy as np


def test(name, yaw, lux):
    base = dict(
        type="scene",
        sensor=dict(
            type="orthographic",
            to_world=T.look_at(origin=[0, 0, 0.1], target=[0, 0, 0], up=[0, 1, 0]) @ T.scale(0.005),
            film=dict(type="hdrfilm", width=96, height=96, rfilter=dict(type="box")),
        ),
        integrator=dict(type="path", max_depth=2),
    )
    mat = dict(type="diffuse", reflectance=dict(type="uniform", value=0.65))
    base["receiver"] = dict(type="rectangle", bsdf=mat)
    panorama(base, name, yaw, lux)
    s = mi.load_dict(base)
    office_light.prepare_scene(s)
    values = []
    for i in range(6):
        v = np.array(mi.render(s, spp=256, seed=128 + i))
        y = v.mean((0, 1), dtype=np.float64) @ [0.2126729, 0.7151522, 0.072175]
        values.append(y * np.pi / 0.65 * 683 * ref["CIE"][:, 1].sum())
    result = {
        "target": lux,
        "measured": np.mean(values),
        "se": np.std(values, ddof=1) / np.sqrt(len(values)),
        "relative_percent": (np.mean(values) / lux - 1) * 100,
    }
    print(name, yaw, result, flush=True)
    return result


if __name__ == "__main__":
    out = {
        k: test(k, r, 10.0)
        for k, r in [("comfy_cafe", -50), ("warm_bar", -109), ("warm_restaurant_night", -115)]
    }
    (folder / "env-irradiance.json").write_text(json.dumps(out, indent=2))
    assert all(abs(m["relative_percent"]) < 2 for m in out.values())
