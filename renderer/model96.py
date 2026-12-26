"""Dimensionless direct light, and a homogeneous two-flux scattering slab."""

import numpy as np
from model95 import normal, tangent, sphere, root, modes

lo = np.array([0, 1, 10, 24, 25, -8, 26, 1, 0.25, 0.005])
hi = np.array([1, 3, 22, 50, 54, 14, 36, 4, 0.85, 0.07])
shop = np.array([1, 3, 17, 39, 50, 9, 33, 2.6, 0.46, 0.028])


def validate(q):
    q = np.asarray(q, float)
    if q.shape != (10,) or not np.all((q >= lo) & (q <= hi)) or np.any(q[:2] % 1):
        raise ValueError("out of model96 domain")
    return q


def slab(s, k):
    g = np.sqrt(k * (k + 2 * s))
    b = np.sinh(g) / g
    c = np.cosh(g)
    return 1 / (c + (s + k) * b), s * b / (c + k * b)  # T and R/(1-R)


def grid(shape, n=6):
    for i in range(n):
        for j in range(n):
            x = (i + 0.5) / n - 0.5
            y = (j + 0.5) / n - 0.5
            if shape:
                r = 0.5 * np.sqrt(x + 0.5)
                yield r * np.cos(2 * np.pi * y), r * np.sin(2 * np.pi * y)
            else:
                yield x, y


def direct(u, q, n=6, training=None):
    shape, count, w, h, d, z, spacing = q[:7]
    a, b, c = u.T
    x = a - d / 103
    y = c - z / 103
    total = 0
    for j in range(int(count)):
        t = b - (j - (count - 1) / 2) * spacing / 103
        if training is not None:
            t = b - training
        v = 0
        for du, dv in grid(shape, n):
            dt = t - du * w / 103
            dy = y - dv * h / 103
            v += (a * x + b * dt + c * dy) / (x * x + dt * dt + dy * dy) ** 2
        v /= n * n
        if training is not None:
            rr = x * x + t * t + y * y
            dot = a * x + b * t + c * y
            l = (w / 103) ** 2 / rr / (16 if shape else 12)
            m = (h / 103) ** 2 / rr / (16 if shape else 12)
            ft = l * (-2 + 12 * t * t / rr - 4 * b * t / dot)
            fy = m * (-2 + 12 * y * y / rr - 4 * c * y / dot)
            return np.column_stack(
                [
                    ft * 10,
                    fy * 10,
                    l * 50,
                    m * 20,
                    t * t / rr,
                    y * y / rr,
                    b * t / dot,
                    c * y / dot,
                ]
            ), np.log(v * rr**2 / dot)
        total += v
    return 2 * abs(x) * total / count


def local(u):
    return np.column_stack([u @ normal, u @ tangent, u[:, 2]])


def reference(u, q, n=6):
    T, B = slab(q[7] * q[8], q[7] * q[9])
    return T * (direct(local(u), q, n) + B)


def fit(x, y, width, rng):
    w = rng.normal(size=(width, x.shape[1])) * 0.6
    b = rng.normal(size=width) * 0.45
    z = np.tanh(x @ w.T + b)
    v = np.linalg.solve(z.T @ z + np.eye(width) * 1e-6, z.T @ y)
    return np.column_stack([w, b, v]).astype("f").ravel()


def train():
    import time

    t = time.perf_counter()
    rng = np.random.default_rng(96)
    X = []
    Y = []
    for shape in [0, 1]:
        q = rng.uniform(lo[:, None], hi[:, None], (10, 32768))
        # effective tangential center for one constituent plate
        u = sphere(32768, rng.random())
        shift = rng.uniform(-36, 36, len(u)) / 103
        # shift handled as an optional training coordinate
        features, target = direct(u, [shape, 1, *q[2:7]], training=shift)
        X.append(features)
        Y.append(target)
    geom = fit(np.vstack(X), np.concatenate(Y), 96, rng)
    x = rng.uniform([0.25, 0.005], [3.4, 0.28], (8192, 2))
    T, B = slab(*x.T)
    glass = fit(
        np.column_stack([np.log(x[:, 0]), x[:, 1] * 5]),
        np.column_stack([np.log(T), np.log(B)]),
        40,
        rng,
    )
    np.save(root / "net96.npy", np.r_[geom, glass])
    print("fit", time.perf_counter() - t, flush=True)
    t = time.perf_counter()
    dims = (2, 3, 2, 2, 3, 2, 2, 33, 65)
    a, b = np.meshgrid(
        np.linspace(0, np.pi, 65), np.linspace(-np.pi / 2, np.pi / 2, 33)
    )
    u = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], 2).reshape(
        -1, 3
    )
    data = np.empty(dims, "f")
    for i in np.ndindex(dims[:7]):
        q = lo[:7] + (hi - lo)[:7] * np.array(i) / (np.array(dims[:7]) - 1)
        data[i] = direct(u, q).reshape(33, 65)
    x, y = np.meshgrid(np.linspace(0.25, 3.4, 65), np.linspace(0.005, 0.28, 33))
    np.save(
        root / "lut96.npy",
        np.concatenate([data.ravel(), *map(np.ravel, slab(x, y))]).astype("f"),
    )
    print("lut", time.perf_counter() - t)


class GPU:
    def __init__(self, mode):
        import cupy as cp

        self.cp = cp
        self.steps = []
        for j in [2, 3] if mode == "corrected" else [modes.index(mode)]:
            data = (
                np.load(root / "lut96.npy")
                if j == 1
                else np.load(root / "net96.npy")
                if j == 2
                else np.array([list(grid(k)) for k in range(2)], "f")
            )
            k = cp.RawKernel(
                "#define MODE %d\n" % j + (root / "volume96.cu").read_text(), "evaluate"
            )
            k.compile()
            self.steps.append((k, cp.asarray(data), 4 if j == 3 else 1))

    def call(self, x, q, y, phase):
        for k, m, s in self.steps:
            k(
                ((len(y) + 256 * s - 1) // (256 * s),),
                (256,),
                (
                    x,
                    q,
                    m,
                    y,
                    np.int32(len(y)),
                    np.int32(phase),
                    np.int32(len(x) // len(q)),
                ),
            )

    def bake(self, u, q, phase):
        cp = self.cp
        x = cp.asarray(u, dtype="f", order="C")
        y = cp.empty(len(x), "f")
        self.call(x, cp.asarray(q, dtype="f").reshape(-1, 10), y, phase)
        return y.get().astype(float)


def project(u, areas, mode, phase, out, q):
    import json, time

    q = validate(q)
    # Shared, cheap point approximation only determines group membership and sampling.
    proxy = reference(u, np.r_[0, q[1:]], 1)
    labels = np.minimum(
        31,
        (32 * np.log(proxy / proxy.min()) / np.log(proxy.max() / proxy.min())).astype(
            int
        ),
    )
    _, labels = np.unique(labels, return_inverse=True)
    t = time.perf_counter()
    gpu = GPU(mode)
    init = time.perf_counter() - t
    t = time.perf_counter()
    y = gpu.bake(u, q, phase)
    elapsed = time.perf_counter() - t
    if not np.isfinite(y).all() or y.min() <= 0:
        raise ValueError("invalid field")
    np.savez(out / "field96.npz", u=u, areas=areas, labels=labels, y=y, q=q)
    (out / "bake96.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                phase=phase,
                n=len(u),
                init=init,
                elapsed=elapsed,
                config=q.tolist(),
            )
        )
    )
    return labels, y, 1.0, proxy


def validation():
    rng = np.random.default_rng(196)
    configs = rng.uniform(lo, hi, (128, 10))
    configs[:, 0] = np.arange(128) % 2
    configs[:, 1] = np.arange(128) // 2 % 3 + 1
    return configs, sphere(1024, 0.289)


if __name__ == "__main__":
    train()
