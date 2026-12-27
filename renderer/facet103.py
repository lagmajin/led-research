"""Static finite specular facets. Distances in m. No emissive shader."""

import mitsuba as mi
import drjit as dr


class Facet(mi.Texture):
    def __init__(self, glass, base=None, rough=False):
        super().__init__(mi.Properties())
        self.glass = glass
        self.rough = rough
        self.base = mi.load_dict(base) if base else None

    def to_string(self):
        return "Facet103"

    def is_spatially_varying(self):
        return True

    def max(self):
        return 1.0

    def field(self, p):
        # World space for this static shot. Oblique lattice to avoid axis alignment.
        x, y, z = p
        pitch = 0.0006 if self.glass else 0.00085
        a = (x * 0.8 + y * 0.6) / pitch
        b = (y * 0.8 - x * 0.6) / pitch
        c = z / pitch
        ix, iy, iz = [mi.UInt32(mi.Int32(dr.floor(v))) for v in (a, b, c)]
        h = ix * 73856093 ^ iy * 19349663 ^ iz * 83492791 ^ 103
        h = (h ^ (h >> 16)) * 0x7FEB352D
        h = (h ^ (h >> 15)) * 0x846CA68B
        h = h ^ (h >> 16)
        u = mi.Float(h & 2047) / 1024.0 - 1
        v = mi.Float((h >> 11) & 2047) / 1024.0 - 1
        weight = mi.Float((h >> 22) < (150 if self.glass else 210))
        return u, v, weight

    def eval_3(self, si, active=True):
        u, v, w = self.field(si.p)
        n = self.base.eval_3(si, active) * 2 - 1 if self.base else mi.Color3f(0, 0, 1)
        amplitude = (0.033 if self.glass else 0.105) * w
        return 0.5 + 0.5 * dr.normalize(n + mi.Color3f(amplitude * u, amplitude * v, 0))

    def eval_1(self, si, active=True):
        r = self.base.eval_1(si, active)
        return dr.lerp(r, dr.minimum(r, 0.095), self.field(si.p)[2])


def apply(scene, glass_only=False):
    counts = [0, 0]
    for key, obj in scene.items():
        if not isinstance(obj, dict) or obj.get("type") != "shapegroup":
            continue
        if key.startswith("asset1_") and "dry" in obj:
            dry = obj["dry"]
            dry["bsdf"] = dict(
                type="normalmap", normalmap=Facet(True), bsdf=dry["bsdf"]
            )
            counts[0] += 1
        if not glass_only and key.startswith(("asset0_", "asset3_")):
            m = obj["shape"]["bsdf"]
            while "bsdf" in m:
                if m["type"] == "normalmap":
                    m["normalmap"] = Facet(False, m["normalmap"])
                m = m["bsdf"]
            if m["type"] == "principled":
                m["roughness"] = Facet(False, m["roughness"], True)
                counts[1] += 1
    assert counts == [4, 0 if glass_only else 4], counts


def diagnostic(scene, path):
    # Deterministic ray test, independent of film path noise.
    import numpy as np

    idx = dr.arange(mi.UInt32, 1920 * 1080)
    sensor = scene.sensors()[0]
    ray, _ = sensor.sample_ray(
        0,
        0.5,
        mi.Point2f((idx % 1920 + 0.5) / 1920, (idx // 1920 + 0.5) / 1080),
        mi.Point2f(0.5),
    )
    si = scene.ray_intersect(ray)
    bs = si.bsdf()
    glass = (
        si.is_medium_transition()
        & mi.has_flag(bs.flags(), mi.BSDFFlags.DeltaReflection)
        & (si.p.y > 4.52)
    )
    ctx = mi.BSDFContext()
    samp, _ = bs.sample(ctx, si, mi.Float(0.0), mi.Point2f(0.5), glass)
    end = scene.ray_intersect(si.spawn_ray(si.to_world(samp.wo)), active=glass)
    hits = mi.Bool(False)
    for obj in scene.shapes():
        if obj.id().startswith("stripPost"):
            hits |= end.shape == mi.ShapePtr(obj)
    top = si.is_valid() & (dr.abs(si.p.z - 0.8152) < 0.0006) & (si.n.z > 0.99)
    response = bs.eval(ctx, si, mi.reflect(si.wi), top)
    for k, v in dict(
        glass=glass, strip=hits & glass, top=top, peak=dr.select(top, response[0], 0.0)
    ).items():
        a = np.array(v).reshape(1080, 1920)
        print(k, a.sum(), flush=True)
        np.save(path / (k + ".npy"), a)
