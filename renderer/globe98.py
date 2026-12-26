import drjit as dr
import mitsuba as mi
from globe97 import Globe, H, W
from model98 import Model, shopq, basis
import numpy as np, json


class SpectralGlobe(Globe):
    def to_string(self):
        return "SpectralGlobe98"

    def bands(self, p, wav):
        d = p - self.centers[0]
        for center in self.centers[1:]:
            r = p - center
            d = dr.select(dr.squared_norm(r) < dr.squared_norm(d), r, d)
        u = dr.normalize(d)
        x = dr.atan2(u.y, u.x) * (W / (2 * np.pi)) + W
        y = dr.clip(
            (dr.atan2(u.z, dr.sqrt(u.x * u.x + u.y * u.y)) / np.pi + 0.5) * (H - 1),
            0,
            H - 1,
        )
        i = mi.UInt32(x)
        j = dr.minimum(mi.UInt32(y), H - 2)
        f = x - mi.Float(i)
        g = y - mi.Float(j)

        def channel(w):
            z = dr.clip((w - 380) * 0.05, 0, 20)
            k = dr.minimum(mi.UInt32(z), 19)

            def plane(idx):
                def row(v):
                    def fetch(h):
                        return dr.gather(
                            mi.Float, self.pixels, idx * W * H + v * W + h % W
                        )

                    return dr.lerp(fetch(i), fetch(i + 1), f)

                return dr.lerp(row(j), row(j + 1), g)

            return dr.lerp(plane(k), plane(k + 1), z - mi.Float(k))

        return mi.Spectrum(*[channel(wav[k]) for k in range(4)])

    def eval(self, si, active=True):
        return self.spd.eval(si, active) * self.bands(si.p, si.wavelengths)

    def eval_1(self, si, active=True):
        return self.bands(si.p, mi.Spectrum(550))[0]

    def sample_spectrum(self, si, sample, active=True):
        w, v = self.spd.sample_spectrum(si, sample, active)
        return w, v * self.bands(si.p, w)


def build(rings, centers, base, options):
    import cupy as cp

    mode, phase, out, q = options
    params = shopq()
    params[:, 0] = q[7]
    model = Model(mode)
    bands = cp.asarray(basis(q))
    moments = model.apply(cp.asarray(params, dtype="f"), phase)
    y = (moments @ bands).get().reshape(-1, H, W)
    assert np.isfinite(y).all() and y.min() > 0
    y[:, [0, -1]] = y[:, [0, -1]].mean(2, keepdims=True)
    tex = SpectralGlobe(base, y, centers)
    np.save(out / "texture98.npy", y)
    (out / "bake98.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                phase=phase,
                config=q[:8].tolist(),
                min=float(y.min()),
                max=float(y.max()),
            )
        )
    )
    print("globe98", mode, y.min(), y.max(), flush=True)
    return [[g for ring in rings for g in ring]], [1.0], [7.2], tex
