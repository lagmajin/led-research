"""MIS proposal for light paths through tea. Does not replace the interface."""

import argparse, json
from types import SimpleNamespace
import numpy as np
from table130 import base, liquid, offset
from silver130 import change
from candle128 import mi, folder
import drjit as dr


def register(center, level, mix, name="guide131", profile=None, tir=None):
    if tir is not None:
        from tir133 import detector
        detect = detector(level)
    narrow, wide, fraction = profile or (0.00045, 0.018, 0.78)

    class Guide(mi.BSDF):
        def __init__(self, p):
            super().__init__(p)
            self.inner = p["original"]
            self.m_flags = self.inner.flags()
            self.m_components = [self.inner.flags(i) for i in range(self.inner.component_count())]

        def guide(self, si):
            # Fixed point for the interface footprint on the mean plane.
            depth = dr.maximum(0.0, level - si.p.z)
            height = center[2] - level
            x = center[0] - si.p.x
            y = center[1] - si.p.y
            rho = dr.sqrt(x * x + y * y)
            u = rho
            for _ in range(4):
                sine = u * dr.rsqrt(u * u + height * height) / 1.333
                cos = dr.sqrt(1.0 - sine * sine)
                u = rho - depth * sine / cos
            d = si.to_local(mi.Vector3f(x * sine / rho, y * sine / rho, cos))
            p = dr.select((si.p.z < level + 0.001) & (d.z > 0.01) & (si.wi.z > 0), mix, 0.0)
            if tir is not None:
                p = dr.select((p > 0) & detect(si), tir, p)
            return d, p

        def proposal(self, d, wo):
            z = dr.dot(d, wo)
            return dr.select(z >= (1 - narrow), fraction / (2 * np.pi * narrow), 0.0) + dr.select(
                z >= (1 - wide), (1 - fraction) / (2 * np.pi * wide), 0.0
            )

        def sample(self, ctx, si, s, u, active=True):
            d, p = self.guide(si)
            pick = s < p
            b, w = self.inner.sample(
                ctx, si, dr.clip((s - p) / (1.0 - p), 0.0, 0.99999994), u, active & ~pick
            )
            size = dr.select(s < fraction * p, (1 - narrow), (1 - wide))
            v = mi.Frame3f(d).to_world(mi.warp.square_to_uniform_cone(u, size))
            wo = dr.select(pick, v, b.wo)
            f, q = self.inner.eval_pdf(ctx, si, wo, active & pick)
            base_pdf = dr.select(pick, q, b.pdf)
            pdf = (1.0 - p) * base_pdf + p * self.proposal(d, wo)
            weight = dr.select(pick, f, w * b.pdf) / dr.maximum(pdf, 1.0e-30)
            b.wo = wo
            b.pdf = pdf
            b.eta = dr.select(pick, 1.0, b.eta)
            b.sampled_type = dr.select(pick, mi.UInt32(+mi.BSDFFlags.DiffuseReflection), b.sampled_type)
            b.sampled_component = dr.select(pick, mi.UInt32(0), b.sampled_component)
            return b, dr.select(active & (pdf > 0), weight, 0.0)

        def eval(self, ctx, si, wo, active=True):
            return self.inner.eval(ctx, si, wo, active)

        def eval_pdf(self, ctx, si, wo, active=True):
            d, p = self.guide(si)
            f, q = self.inner.eval_pdf(ctx, si, wo, active)
            return f, (1.0 - p) * q + p * self.proposal(d, wo)

        def pdf(self, ctx, si, wo, active=True):
            return self.eval_pdf(ctx, si, wo, active)[1]

        def to_string(self):
            return "RefractedGuide[]"

    mi.register_bsdf(name, lambda p: Guide(p))


def build(a):
    s = base.build(a)
    liquid(s, 0.35)
    if a.mis:
        s["integrator"]["type"] = "volpathmis"
    if a.measured:
        raw = np.loadtxt(
            folder.parents[1] / "experiments/combustion/131-tea-paths/black131.csv", delimiter=","
        )
        trans = np.interp(np.arange(360, 831, 5), raw[:, 0], raw[:, 1])
        mu = -np.log(np.clip(trans, 0.005, 1.0)) * a.measured / 0.01
        s["liquid130"]["interior"]["sigma_t"]["values"] = ",".join(map(str, mu))

    change(s, "silver")
    burner = next(v for k, v in s.items() if k.startswith("burner_"))
    center = list(map(float, burner["emitter"]["center"]))
    print("flame", center, flush=True)
    level = offset("cup_small_01", True) + 0.0528
    (cup,) = [v for v in s.values() if isinstance(v, dict) and "cup_small_01" in v.get("filename", "")]
    if a.brush:
        metal = s["silver130"]["bsdf"]
        del metal["alpha"]
        metal.update(alpha_u=0.014, alpha_v=0.0315)
        if a.grain:
            from brush131 import polish

            polish(metal)
    if a.mix or getattr(a, "explicit_cup", False):
        plugin = getattr(a, "guide_name", "guide131")
        register(center, level, a.mix, plugin, getattr(a, "profile", None), getattr(a, "tir", None))
        cup["bsdf"] = dict(type=plugin, original=cup["bsdf"])
    if getattr(a, "macro", False):
        target = [0.141, -0.145, 0.006]
        eye = [0.155, -0.297, 0.129]
        s["sensor"].update(
            type="perspective",
            fov=18.0,
            to_world=mi.ScalarTransform4f.look_at(origin=eye, target=target, up=[0, 0, 1]),
        )
        for key in ["focus_distance", "aperture_radius"]:
            s["sensor"].pop(key, None)
    if a.patch:
        x, y, w, h = a.patch
        s["sensor"]["film"].update(crop_offset_x=x, crop_offset_y=y, crop_width=w, crop_height=h)
    return s


def args():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--patch", type=int, nargs=4)
    p.add_argument("--blocks", type=int, default=16)
    p.add_argument("--spp", type=int, default=128)
    p.add_argument("--mix", type=float, default=0.42)
    p.add_argument("--seed", type=int, default=313100)
    p.add_argument("--route", choices=["all", "env", "nee", "surface", "other"], default="all")
    p.add_argument("--measured", type=float, default=0.0)
    p.add_argument("--grain", action="store_true")
    p.add_argument("--brush", action="store_true")
    p.add_argument("--macro", action="store_true")
    p.add_argument("--mis", action="store_true")
    a = p.parse_args()
    c = json.loads((folder / "t130-light.json").read_bytes())
    for key in ["seconds", "setup"]:
        c.pop(key)
    c.update(vars(a))
    if not (
        0 <= a.mix < 1
        and a.name.replace("-", "").isalnum()
        and a.blocks > 0
        and a.blocks % 2 == 0
        and a.spp > 0
        and np.isfinite(a.measured)
        and a.measured >= 0
    ):
        p.error("Invalid run parameters")
    if a.grain and not a.brush:
        p.error("--grain requires --brush")
    if a.patch:
        x, y, w, h = a.patch
        if min(x, y) < 0 or min(w, h) < 1 or x + w > 1920 or y + h > 1080:
            p.error("Film crop outside image")
    return SimpleNamespace(**c)


if __name__ == "__main__":
    a = args()
    level = offset("cup_small_01", True) + 0.0528

    def hits(si):
        if a.route in ("env", "nee"):
            return mi.Bool(False)
        p = si.p + si.to_world(si.wi) * si.t
        near = (
            (dr.square(p.x - 0.063) + dr.square(p.y + 0.088) < 0.04545**2)
            & (p.z > level - 0.00001)
            & (p.z < level + 0.0012)
        )
        return near if a.route == "surface" else ~near

    base.render(
        a, build, hit_filter=hits if a.route != "all" else None, connections=a.route in ("all", "nee")
    )
