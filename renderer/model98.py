"""Rotationally invariant shell transport, 32 Legendre moments per wavelength."""

from pathlib import Path
import numpy as np

root = Path(__file__).parent
lo = np.array([1.0, 0.25, 0.001])
hi = np.array([4.0, 3.5, 0.10])


def transform(x):
    return np.exp(np.log(lo) + x * np.log(hi / lo))


def domain(q):
    return np.log(q / lo) / np.log(hi / lo)


def testset():
    return transform(np.random.default_rng(298).random((128, 3)))


def transport(q, seed, n=65536, limit=4096):
    import cupy as cp

    global kernel
    if "kernel" not in globals():
        kernel = cp.RawKernel((root / "shell98.cu").read_text(), "transport")
    assert (
        n % 256 == 0
        and n <= 2**20
        and len(q) <= 1024
        and 0 <= seed < 2**20
        and limit <= 4096
    )
    y = cp.zeros((len(q), n // 256, 34), "f")
    kernel((n // 256, len(q)), (256,), (q, y, np.uint32(seed), np.int32(limit)))
    return y.sum(1) / n


def train():
    import cupy as cp, time

    rng = np.random.default_rng(98)
    coords = np.indices((7, 7, 7)).reshape(3, -1).T / 6.0
    x = np.vstack([coords, rng.random((512, 3))])
    q = cp.asarray(transform(x), dtype="f")
    start = time.perf_counter()
    y = transport(q, 98001).get()
    print(
        "training MC", time.perf_counter() - start, "trunc", y[:, 32].max(), flush=True
    )
    y = y[:, :32].astype(float)
    w = rng.normal(size=(3, 80)) * 0.92
    b = rng.normal(size=80) * 0.65
    z = np.tanh((x * 2 - 1) @ w + b)
    v = np.linalg.solve(z.T @ z + np.eye(len(b)) * 1e-3, z.T @ y)
    np.savez(root / "net98.npz", w=w.astype("f"), b=b.astype("f"), v=v.astype("f"))
    np.save(root / "lut98.npy", y[:343].astype("f"))


def basis(fixture, degree_count=32):
    from scipy.special import sph_harm_y
    from model96 import direct, local

    # Gauss-Legendre in z; Fourier in azimuth.
    z, w = np.polynomial.legendre.leggauss(96)
    a, b = np.meshgrid(np.arange(256) * 2 * np.pi / 256, z)
    r = np.sqrt(1 - b * b)
    u = np.stack([r * np.cos(a), r * np.sin(a), b], 2).reshape(-1, 3)
    F = direct(local(u), fixture, 12).reshape(96, 256)
    freq = np.fft.rfft(F, axis=1) * (2 * np.pi / 256) * w[:, None]
    theta = np.linspace(np.pi, 0, 129)
    maps = []
    for l in range(degree_count):
        m = np.arange(l + 1)
        coeff = np.sum(
            freq[:, : l + 1] * sph_harm_y(l, m, np.arccos(z)[:, None], 0).real, axis=0
        )
        band = coeff * sph_harm_y(l, m, theta[:, None], 0).real
        maps.append(np.fft.irfft(band, n=256, axis=1) * 256)
    return np.stack(maps).astype("f").reshape(degree_count, -1)


def shopq():
    return np.loadtxt(root / "slab98.csv", delimiter=",")[:, 2:5].copy()


class Model:
    def __init__(self, mode):
        import cupy as cp

        self.mode = mode
        self.cp = cp
        self.data = []
        if mode == "lut":
            self.data = [cp.asarray(np.load(root / "lut98.npy"))]
            self.lut = cp.RawKernel((root / "shell98.cu").read_text(), "lut_interp")
        elif mode in ("neural", "corrected"):
            with np.load(root / "net98.npz") as d:
                self.data = [cp.asarray(d[k]) for k in ("w", "b", "v")]
        self.lo = cp.asarray(lo, dtype="f")
        self.scale = cp.asarray(1 / np.log(hi / lo), dtype="f")

    def apply(self, q, phase=1, n=65536, seed=413081):
        cp = self.cp
        if self.mode == "full":
            result = cp.empty((len(q), 32), "f")
            for j in range(4):
                result[j::4] = transport(
                    cp.ascontiguousarray(q[j::4]), seed + j * 100003, n
                )[:, :32]
            return result
        if self.mode == "lut":
            result = cp.empty((len(q), 32), "f")
            self.lut(
                ((len(q) * 32 + 255) // 256,),
                (256,),
                (q, self.data[0], result, np.int32(len(q))),
            )
            return result
        x = cp.clip(cp.log(q / self.lo) * self.scale, 0, 1)
        w, b, v = self.data
        result = cp.tanh((x * 2 - 1) @ w + b) @ v
        if self.mode == "corrected":
            y = transport(cp.ascontiguousarray(q[phase::4]), seed + phase * 100003, n)[
                :, :32
            ]
            result[phase::4] += 4 * (y - result[phase::4])
        return result


if __name__ == "__main__":
    train()
