from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


p = read("paths").reshape(4, 18, 3, 300)
w = read("wide").reshape(4, 8, 490)
r = read("../168-normal/strip").reshape(4, 6, 3, 300)
assert np.allclose(p[:, 9], r[:, 1])
assert np.allclose(w[:, :, 190:], p[:, 10:, 1], atol=1e-3)
np.set_printoptions(precision=4, suppress=True)


def peak(a):
    return a[..., :200].argmax(-1) + 490


print("HDR full direct spec12 spec48")
print(
    np.c_[
        peak(r[:, 0, 1]),
        peak(p[:, 9, 1]),
        peak(p[:, 14, 1] + p[:, 15, 1]),
        peak(p[:, 5, 1]),
        peak(p[:, 15, 1]),
    ]
)
print("free peak, visibility 50%, blocked by frame, shade at free peak and at 50%")
for row in w:
    i = row[3].argmax()
    j = np.argmax(row[1] >= 0.5)
    print(i + 300, j + 300, row[6:, i], row[6:, j], row[1, i], row[1, j])
print("12-48 visible and spec mean absolute and maximum")
for k in [1, 5]:
    err = abs(p[:, k] - p[:, 10 + k])
    print(err.mean(), err.max())
print("fraction total sky direct diffuse direct glossy residual at peak")
for row in p:
    k = peak(row[9, 1]) - 490
    weights = row[[8, 4, 5], 1, k] / row[9, 1, k]
    print(weights, 1 - weights.sum())
print(
    "max spec shift, full-spec",
    abs(peak(p[:, 5]) - peak(p[:, 15])).max(),
    abs(peak(p[:, 9]) - peak(p[:, 15])).max(),
)

probe = read("probe").reshape(3, 4, 2, 300)
geom = read("geometry")
print(
    "max unrelated vertex displacement mm",
    1000 * abs(geom[geom[:, 2] == 0, 0] - geom[geom[:, 2] == 0, 1]).max(),
)
print(
    "local, +10,+20",
    peak(probe[:, :, 1]),
    abs(peak(probe[:, 1:, 1]) - peak(r[1:, 0, 1])).mean(1),
)
print("restore change", abs(probe[0, :, 0] - p[:, 1, 1]).max())
assert np.max(abs(peak(p[:, 5]) - peak(p[:, 15]))) <= 1
assert np.allclose(w[np.arange(4), 7, w[:, 3].argmax(1)], 1, atol=1e-5)


a = read("../145-disk/audit").reshape(-1, 3, 42)
m = read("meter").reshape(2, 4, 2, 2, 8)
k = read("direct").reshape(2, 4, 3, 4)
assert np.all(m[:, :, :, :, :2] == k[:, :, None, :1, 1:3]) and np.all(
    k[:, :, 0, 0] == np.array([0, 10])[:, None]
)
i = [
    np.flatnonzero((a[:, 0, 0] == d) & (a[:, 0, 1] == t / 10)).item()
    for d, t in k[0, :, 0, 1:3]
]
s, f = m[:, :, 0, :, 5:], m[:, :, 1, :, 5:]
E = s + ((f - s) / 50000 + k[:, :, None, :, 3]) * a[i, 0, 16][None, :, None, None]
err = abs(E.mean(2) - a[i, :, 3])
print(
    "MAE, max, seat wise, seed delta",
    err[:, 1:].mean((1, 2)),
    err[:, 1:].max((1, 2)),
    err[:, 1:].mean(1),
    abs(E[:, :, 0] - E[:, :, 1]).max((1, 2)),
)
v = read("profiles").reshape(2, 4, 300)
print("full", peak(v), abs(peak(v[:, 1:]) - peak(r[1:, 0, 1])).mean(1))


def norm(x):
    return x[..., :200] / x[..., 220:].mean(-1, keepdims=True)


print("EV", abs(np.log2(norm(v[:, 1:]) / norm(r[1:, 0, 1]))).mean((1, 2)))
assert np.allclose(peak(p[:, 9, 1]), peak(p[:, 14, 1] + p[:, 15, 1]), atol=1)
assert (
    abs(peak(v[1, 1:]) - peak(r[1:, 0, 1])).mean()
    < abs(peak(v[0, 1:]) - peak(r[1:, 0, 1])).mean()
)

assert err[1, 1:].mean() > err[0, 1:].mean()
print(
    "mean direct and background by seat",
    (k[:, 1:, :, 3] * a[i[1:], 0, 16][None, :, None]).mean(1),
    (E[:, 1:].mean(2) - k[:, 1:, :, 3] * a[i[1:], 0, 16][None, :, None]).mean(1),
)
