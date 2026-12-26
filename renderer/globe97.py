"""Continuous bilinear scalar texture times the original spectral radiance."""

import numpy as np
import mitsuba as mi
import drjit as dr
import json, time
from model96 import reference

W, H = 256, 129


def nodes():
    a, z = np.meshgrid(
        np.arange(W) * 2 * np.pi / W, np.linspace(-np.pi / 2, np.pi / 2, H)
    )
    return np.stack(
        [np.cos(a) * np.cos(z), np.sin(a) * np.cos(z), np.sin(z)], 2
    ).reshape(-1, 3)


class Globe(mi.Texture):
    def __init__(self, base, pixels, centers):
        super().__init__(mi.Properties())
        self.spd = mi.load_dict(base)
        self.upper = float(pixels.max() * np.fromstring(base["values"], sep=",").max())
        self.pixels = mi.Float(pixels.ravel().astype("f"))
        self.centers = [mi.Point3f(*map(float, center)) for center in centers]

    def max(self):
        return self.upper

    def to_string(self):
        return "Globe97"

    def is_spatially_varying(self):
        # Choose uniform surface sampling, not generic UV importance sampling.
        return False

    def scale(self, p):
        d = p - self.centers[0]
        for center in self.centers[1:]:
            r = p - center
            d = dr.select(dr.squared_norm(r) < dr.squared_norm(d), r, d)
        u = dr.normalize(d)
        x = dr.atan2(u.y, u.x) * (W / (2 * np.pi)) + W
        t = dr.sqrt(dr.maximum(0, u.x * u.x + u.y * u.y))
        y = dr.clip((dr.atan2(u.z, t) / np.pi + 0.5) * (H - 1), 0, H - 1)
        i = mi.UInt32(x)
        j = dr.minimum(mi.UInt32(y), H - 2)
        f = x - mi.Float(i)
        g = y - mi.Float(j)

        def row(k):
            def fetch(h):
                return dr.gather(mi.Float, self.pixels, k * W + h % W)

            return dr.lerp(fetch(i), fetch(i + 1), f)

        return dr.lerp(row(j), row(j + 1), g)

    def eval(self, si, active=True):
        return self.spd.eval(si, active) * self.scale(si.p)

    def eval_1(self, si, active=True):
        return self.scale(si.p)

    def sample_spectrum(self, si, sample, active=True):
        w, v = self.spd.sample_spectrum(si, sample, active)
        return w, v * self.scale(si.p)

    def pdf_spectrum(self, si, active=True):
        return self.spd.pdf_spectrum(si, active)


def build(rings, centers, base, options):
    from gpu97 import GPU

    mode, phase, out, q = options
    u = nodes()
    gpu = GPU(mode)
    start = time.perf_counter()
    y = gpu.bake(u, q, phase).reshape(H, W)
    elapsed = time.perf_counter() - start
    assert np.isfinite(y).all() and y.min() > 0
    y[[0, -1]] = y[[0, -1]].mean(axis=1, keepdims=True)
    tex = Globe(base, y, centers)
    parts = [g for ring in rings for g in ring]
    import trimesh

    g = trimesh.util.concatenate([a[0] for a in rings])
    d = g.triangles_center - centers[0]
    d /= np.linalg.norm(d, axis=1)[:, None]
    measured = np.array(tex.scale(mi.Point3f(g.triangles_center.T.astype("f"))))
    target = reference(d, q)
    areas = g.area_faces
    rmse = float(np.sqrt(np.average((measured - target) ** 2, weights=areas)))
    flux = float((areas @ measured / (areas @ target) - 1) * 100)
    np.save(out / "texture97.npy", y)
    (out / "bake97.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                phase=phase,
                config=q.tolist(),
                elapsed=elapsed,
                fieldRMSE=rmse,
                fluxPercent=flux,
            )
        )
    )
    print("texture", rmse, flux, flush=True)
    return [parts], [1.0], [7.2], tex
