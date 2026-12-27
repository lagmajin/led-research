"""Independent check of the half-space solver in the scene integrator at 635 nm.
All geometric lengths here are in millimetres. A fixed, collimated source is
continued analytically to the medium side of a planar dielectric interface.
"""

import argparse, json
import numpy as np
from office_realistic import mi

mi.set_variant("cuda_ad_mono")
import drjit as dr
from study128_wax import angles, models, reference, out

T = mi.ScalarTransform4f


def register(model, tilt=20.0):
    t, rho, g, eta, r, radius = model
    u = float(np.sin(np.radians(tilt)) / eta)
    v = float(np.sqrt(1 - u * u))

    class Beam(mi.Emitter):
        def __init__(self, props):
            super().__init__(props)
            self.m_flags = mi.EmitterFlags.DeltaDirection

        def sample_direction(self, it, sample, active=True):
            ds = dr.zeros(mi.DirectionSample3f, dr.width(it.p))
            ds.d = mi.Vector3f(-u, 0.0, -v)
            ds.dist = dr.maximum(it.p.z / v, 1.0e-7)
            ds.p = it.p + ds.d * ds.dist
            ds.n = mi.Normal3f(0.0, 0.0, 1.0)
            ds.delta = mi.Bool(True)
            ds.time = it.time
            ds.emitter = mi.EmitterPtr(self)
            ds.pdf = mi.Float(1.0)
            mask = (it.p.z > 0.0) & ((dr.square(ds.p.x) + dr.square(ds.p.y)) <= radius**2)
            return ds, mi.Spectrum(dr.select(active & mask, 1.0, 0.0))

        def eval(self, *args):
            return mi.Spectrum(0.0)

        def eval_direction(self, *args):
            return mi.Spectrum(0.0)

        def pdf_direction(self, *args):
            return mi.Float(0.0)

        def bbox(self):
            return mi.ScalarBoundingBox3f(
                mi.ScalarPoint3f(-radius, -radius, 0.0), mi.ScalarPoint3f(radius, radius, 0.0)
            )

        def to_string(self):
            return "InternalCollimatedBeam[]"

    mi.register_emitter("internal_beam128", lambda props: Beam(props))


def measurement(model, theta, spp, blocks, mode="beam", boundary=100):
    t, rho, g, eta, r, radius = model
    extent = boundary
    phase = dict(type="hg", g=g) if g else dict(type="isotropic")
    medium = dict(
        type="homogeneous", sigma_t=float(t), albedo=float(rho), phase=phase, sample_emitters=True
    )
    eye = [r - 5.0 * np.tan(np.deg2rad(theta)), 0.0, -5.0]
    spec = dict(
        type="scene",
        integrator=dict(type="volpath", max_depth=-1, rr_depth=5),
        sensor=dict(
            type="orthographic",
            near_clip=0.001,
            to_world=T.look_at(origin=eye, target=[r, 0.0, 0.0], up=[0, 1, 0]) @ T.scale(0.001),
            film=dict(
                type="hdrfilm", width=64, height=64, pixel_format="luminance", rfilter=dict(type="box")
            ),
        ),
        slab=dict(
            type="cube",
            to_world=T.translate([0, 0, 0.5 * extent]) @ T.scale([extent, extent, 0.5 * extent]),
            bsdf=dict(type="dielectric", int_ior=float(eta), ext_ior=1.0),
            interior=medium,
        ),
    )
    if mode == "beam":
        spec["source"] = dict(type="internal_beam128")
    else:
        if mode == "open":
            spec["slab"]["bsdf"] = dict(type="null")
        elif mode != "external":
            raise ValueError(mode)
        # Negative control. An external delta light cannot make this refractive
        # connection via a straight shadow ray in ordinary unidirectional NEE.
        a = np.radians(20.0)
        spec["source"] = dict(type="directional", direction=[np.sin(a), 0.0, np.cos(a)], irradiance=1.0)
    scene = mi.load_dict(spec)
    y = []
    for i in range(blocks):
        x = np.array(mi.render(scene, spp=spp, seed=90000 + i + int(theta + 90) * 100))
        assert np.isfinite(x).all()
        y.append(x[..., 0].mean(dtype=float))
    return y


def batch(name, theta, spp, blocks, extent=100):
    pars = models[name]
    register(pars)
    dest = {}
    for angle in theta:
        x = measurement(pars, float(angle), spp, blocks, boundary=extent)
        # One common factor 4*pi from the HG convention and eta^2 for the
        # reverse camera crossing; no arbitrary angular rescaling.
        Y = np.array(x) * 4 * np.pi * pars[3] ** 2
        inc = 1.0 - reference["fresnel"](np.cos(np.deg2rad(angle)), 1.0, pars[3])
        print(
            name,
            angle,
            "raw %.7g scaled %.7g SE %.3g, angular response before surface %.7g"
            % (np.mean(x), Y.mean(), Y.std(ddof=1) / np.sqrt(blocks), Y.mean() / inc),
            flush=True,
        )
        dest[str(int(angle))] = x
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(models), default="caption")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--extent", type=float, default=100.0)
    a = p.parse_args()
    if a.quick:
        # This external plane wave is wider than the test spot. Even with the
        # aperture removed, a smooth interface blocks a straight NEE connection.
        control = measurement(models[a.model], 0.0, 128, 2, "external")
        print("external delta control", control)
        assert np.array_equal(control, [0.0, 0.0])
        if a.model == "caption":
            (out / "beam-external.json").write_text(json.dumps(control))
        batch(a.model, [-60, 0, 60], 128, 3, a.extent)
    else:
        data = batch(a.model, angles, 256, 16, a.extent)
        (out / f"beam-{a.model}-{int(a.extent)}.json").write_text(json.dumps(data))
