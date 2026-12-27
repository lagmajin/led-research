"""Endpoint lookup for a curved wick surrounded by an axisymmetric gas."""

import hashlib
import runpy
import time
from pathlib import Path
import numpy as np
from flame128_table import ref, check, folder, R, H
from flame128 import mi, dr

source = check.with_name("bent.py")
wick = runpy.run_path(str(source))


def table(shape=(17, 81, 25, 97), steps=96, model="zoned"):
    """Store radius/height as packed slices; interpolate radius explicitly."""
    key = check.read_bytes() + source.read_bytes() + Path(__file__).read_bytes()
    digest = hashlib.sha256(key + repr((shape, steps, model)).encode()).hexdigest()[:14]
    path = folder / f"bent-{digest}.npy"
    if path.is_file():
        return np.load(path)
    import cupy as cp

    start = time.perf_counter()
    nr, nz, nc, na = shape
    vol = np.empty((*shape, 5), np.float32)
    a = cp.linspace(-np.pi / 2, np.pi / 2, na, dtype=cp.float32)[None, None, :]
    c = cp.linspace(-1, 1, nc, dtype=cp.float32)[None, :, None]
    z = cp.linspace(0, wick["MAX_Z"], nz, dtype=cp.float32)[:, None, None]
    for i, r in enumerate(cp.linspace(0, wick["MAX_R"], nr, dtype=cp.float32)):
        for j in range(0, nz, 8):
            vol[i, j : j + 8] = cp.asnumpy(wick["outward"](ref, r, z[j : j + 8], c, a, steps, cp, model))
    assert np.all(np.isfinite(vol)) and vol.min() >= 0.0
    np.save(path, vol)
    print("wick table", shape, vol.nbytes, "bytes, build time", time.perf_counter() - start, flush=True)
    return vol


class Bend:
    def __init__(self, vol=None, model="zoned"):
        self.model = model
        vol = table(model=model) if vol is None else vol
        nr, nz, nc, na, _ = vol.shape
        self.dims = nr, nz, nc, na
        buf = vol.reshape(nr * nz, nc, na, 5)
        texture = lambda a: mi.Texture3f(mi.TensorXf(np.ascontiguousarray(a)))
        self.soot = texture(buf[..., :4])
        self.line = texture(buf[..., 4:])

    def intersect(self, p, d):
        # Parametrize the same line by an origin close to the capsule.
        ok, e, temp, _ = wick["hit"](tuple(p), tuple(d), dr)
        return ok, mi.Point3f(*e), temp

    def integral(self, e, d, ok):
        nr, nz, nc, na = self.dims
        r = dr.sqrt(dr.square(e.x) + dr.square(e.y))
        h = dr.sqrt(dr.square(d.x) + dr.square(d.y))
        cos = dr.clip((e.x * d.x + e.y * d.y) / dr.maximum(h * r, 1e-15), -1.0, 1.0)
        angle = dr.atan2(d.z / H, h / R) / np.pi + 0.5
        f = dr.clip(r / float(wick["MAX_R"]), 0.0, 1.0) * (nr - 1)
        z = dr.clip(e.z / float(wick["MAX_Z"]), 0.0, 1.0) * (nz - 1)
        floor = dr.minimum(dr.floor(f), float(nr - 2))

        def at(index):
            v = mi.Point3f(
                (angle * (na - 1) + 0.5) / na,
                ((cos * 0.5 + 0.5) * (nc - 1) + 0.5) / nc,
                (index * nz + z + 0.5) / (nr * nz),
            )
            return [*self.soot.eval(v, ok), self.line.eval(v, ok)[0]]

        return [dr.lerp(p, q, f - floor) for p, q in zip(at(floor), at(floor + 1.0))]


def verify(geometry):
    p, d = wick["lines"]()
    ok, e, temp, t = wick["hit"](p, d)
    r, z, phi, a = wick["coords"](np.array(e)[:, ok], d[:, ok])
    raw = wick["outward"](ref, r, z, phi, a, 256, model=geometry.model)
    # Test at a displaced ray origin to reveal roundoff and direction errors.
    x = mi.Point3f(np.float32(p + 0.013 * d))
    direction = dr.normalize(mi.Vector3f(np.float32(d)))
    mask, point, heat = geometry.intersect(x, direction)
    output = np.stack([np.array(i) for i in geometry.integral(point, direction, mask)], -1)[ok]
    print(
        "GPU vs NumPy intersections:",
        np.count_nonzero(ok != np.array(mask)),
        "max position delta m",
        np.max(abs(np.array(e)[:, ok] - np.array(point)[:, ok])),
        "temperature max K",
        np.max(abs(np.array(heat)[ok] - temp[ok])),
    )
    assert np.array_equal(ok, np.array(mask))
    assert np.max(abs(np.array(e)[:, ok] - np.array(point)[:, ok])) < 1e-6
    w = ref["W"]

    def radiometry(data, T):
        return ref["xyz"](
            ref["recover"](data, w) + ref["planck"](w, T[:, None]) * data[:, 3, None] ** (550.0 / w)
        )

    A = radiometry(raw, temp[ok])
    B = radiometry(output, np.array(heat)[ok])
    diff = abs(A - B)
    print(
        "XYZ L1 %", 100 * diff.sum(0) / A.sum(0), "peak-normalized max %", 100 * diff.max(0) / A.max(0)
    )
    print("transmission to wick max", abs(raw[:, 3] - output[:, 3]).max())
    for i in range(5):
        residual = abs(output[:, i] - raw[:, i])
        print(
            i,
            "L1 %, peak-normalized max %",
            100 * residual.sum() / raw[:, i].sum(),
            100 * residual.max() / raw[:, i].max(),
        )
    assert diff[:, 1].sum() / A[:, 1].sum() < 0.01 and diff[:, 1].max() / A[:, 1].max() < 0.02
    return dict(
        rays=len(ok),
        hits=int(ok.sum()),
        Y_L1_percent=100 * diff[:, 1].sum() / A[:, 1].sum(),
        peak_error_percent=100 * diff[:, 1].max() / A[:, 1].max(),
        max_position_um=1e6 * np.max(abs(np.array(e)[:, ok] - np.array(point)[:, ok])),
    )


if __name__ == "__main__":
    mi.set_variant("cuda_ad_spectral")
    verify(Bend())
