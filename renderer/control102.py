"""Transport controls under the captured environment and a uniform field."""

from warm102 import mi, tex, out, lum, np, json


def controls():
    T = mi.ScalarTransform4f
    data = {}

    def probe(name, bsdf=None, uniform=False, angle=False):
        pos = [0, -1 if angle else 0, 1]
        sensor = dict(
            type="orthographic",
            to_world=T.look_at(origin=pos, target=[0, 0, 0], up=[0, 1, 0])
            @ T.scale(0.01),
            film=dict(type="hdrfilm", width=48, height=48, rfilter=dict(type="box")),
        )
        d = dict(
            type="scene",
            sensor=sensor,
            integrator=dict(type="volpath", max_depth=48, rr_depth=32),
        )
        d["sky"] = (
            dict(type="constant", radiance=1.0)
            if uniform
            else dict(
                type="envmap",
                bitmap=mi.Bitmap(tex),
                to_world=T.rotate([0, 0, 1], 249) @ T.rotate([1, 0, 0], 90),
            )
        )
        if name == "slab":
            d["shape"] = dict(
                type="cube",
                to_world=T.scale([0.5, 0.5, 0.005]),
                bsdf=dict(type="dielectric", int_ior=1.52, ext_ior=1.0),
                interior=dict(type="homogeneous", albedo=0.0, sigma_t=50.0),
            )
        elif bsdf:
            d["shape"] = dict(type="rectangle", bsdf=bsdf)
        s = mi.load_dict(d)
        data[name] = [
            np.array(mi.render(s, spp=256, seed=10204 + i))
            .mean((0, 1), dtype=float)
            .tolist()
            for i in range(6)
        ]
        print(name, np.mean(data[name], axis=0), flush=True)

    probe("blank", uniform=True)
    probe("slab", uniform=True)
    probe("grey", dict(type="diffuse", reflectance=0.18))
    probe("mirror", dict(type="conductor", material="none"), angle=True)
    return data


h, w = tex.shape[:2]
t = (np.arange(h // 2) + 0.5) * np.pi / h
d = {
    "upperRows": tex[: h // 2].mean(1, dtype=float).tolist(),
    "mirrorTexels": tex[
        h // 4 - 1 : h // 4 + 1,
        int(w * (0.5 + 69 / 360) - 0.5) : int(w * (0.5 + 69 / 360) - 0.5) + 2,
    ].tolist(),
    "width": w,
}
for v in ["cuda_ad_spectral", "cuda_ad_rgb"]:
    mi.set_variant(v)
    d[v] = controls()
(out / "controls.json").write_text(json.dumps(d))
