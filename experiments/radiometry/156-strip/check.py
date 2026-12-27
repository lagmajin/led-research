"""Independent host reconstruction of the CuPy strip integral and photometric checks."""

from pathlib import Path
import numpy as np


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


a = read("area")
b = read("bench")
lo, hi = read("weighted").reshape(2, 91, 8)
ref = read("../155-side/partial").reshape(7, 2, 13, 6)[:, 1].reshape(-1, 6)
assert np.allclose(a[:, [0, 1, 8]], ref[:, [0, 2, 5]]) and np.allclose(
    a[:, :2], hi[:, :2]
)
assert (
    np.allclose(lo[:, :2], hi[:, :2])
    and np.all(lo[:, 2] == 1024)
    and np.all(hi[:, 2] == 32768)
)


def cdf(x):
    z = np.clip(x / 0.008, -1, 1)
    return 0.5 + (np.arcsin(z) + z * np.sqrt(1 - z * z)) / np.pi


def strip(w, n):
    j = np.arange(n)
    mu = 1 - (1 - np.cos(np.deg2rad(0.266))) * (j + 0.5) / n
    u = np.cross(w, [0, 0, 1])
    u = u / np.linalg.norm(u)
    phi = np.pi * (3 - np.sqrt(5)) * j
    q = mu[:, None] * w + np.sqrt(1 - mu * mu)[:, None] * (
        np.cos(phi[:, None]) * u + np.sin(phi[:, None]) * np.cross(w, u)
    )
    s = q[:, 0] / q[:, 1]
    return np.maximum(
        0, cdf(0.283 - 2.303 + 1.589178502479551 * s) - cdf(-0.008 + 0.004 * s)
    ).mean()


np.set_printoptions(precision=7, suppress=True)
host = np.array([strip(w, 1024) for w in a[:, 2:5]])
print("host max", abs(host - a[:, 6]).max())
assert np.allclose(host, a[:, 6], atol=1e-12, rtol=0)


def stats(e):
    return np.c_[np.abs(e).mean(0), np.abs(e).max(0)]


print("against 131072 strip", stats(a[:, 5:] - a[:, 9:10]))
print("against 131072 trace", stats(a[:, 5:] - a[:, 10:11]))
print("50klx low vs high strip, high trace, product, no plate error")
print(
    stats(
        50000
        * np.c_[
            lo[:, 3] - hi[:, 3],
            hi[:, 4] - hi[:, 3],
            hi[:, 5] - hi[:, 3],
            hi[:, 6] - hi[:, 7],
        ]
    )
)
ctrl = read("control")
print("control max", abs(ctrl[:, 4] - ctrl[:, 5]).max())
print("height counterexample", read("height"))
for n, k in [(256, 0), (1024, 0), (32768, 0), (32768, 1)]:
    t = b[(b[:, 0] == n) & (b[:, 1] == k), 3]
    print(n, k, len(t), np.quantile(t, [0, 0.5, 1]))
    assert len(t) == 9 and min(t) > 0
assert abs(a[:, 7] - a[:, 10]).max() < 0.002
assert abs(hi[:, 4] - hi[:, 3]).mean() < abs(hi[:, 5] - hi[:, 3]).mean()
assert read("height")[1, 1] > 0.68 and read("height")[1, 2] == 0
a0 = read("../145-disk/audit")[1::3]
s, f = read("../147-photo/width_indirect")[1::3].T
rec = read("recorded").reshape(2, 7, 8)
ix = np.array(
    [
        np.flatnonzero((a0[:, 0] == day) & (a0[:, 1] == h)).item()
        for day, h in rec[0, :, :2]
    ]
)
d = a0[ix, 16]
bg = s[ix] + (f[ix] - s[ix]) * d / 50000
bare = bg + d * read("../147-photo/width")[1::3][ix]
fast = bg + d * rec[0, :, 7]
print("day ref 147 strip(no plate)", np.c_[a0[ix, 0], a0[ix, 3], bare, fast].round(3))
print(
    "MAE vs meter and peak change",
    np.abs(bare - a0[ix, 3]).mean(),
    np.abs(fast - a0[ix, 3]).mean(),
    abs(fast - bare).max(),
)
assert abs(fast - bare).max() < 100
