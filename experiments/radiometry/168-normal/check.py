from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


m = np.concatenate(
    [
        read("../167-energy/meter").reshape(3, 4, 2, 2, 8)[2:],
        read("meter").reshape(4, 4, 2, 2, 8),
    ]
).transpose(1, 0, 2, 3, 4)
assert np.all(m[:, :, :, :, :2] == m[:, :1, :1, :1, :2])
assert np.all(m[..., 2] == np.array([0.08, -2, 2, -1, 1])[None, :, None, None])
assert np.all(m[..., 3] == np.array([0, 50000])[:, None]) and np.all(
    m[..., 4] == [142, 153]
)
a = read("../145-disk/audit").reshape(-1, 3, 42)
idx = [
    np.flatnonzero((a[:, 0, 0] == d) & (a[:, 0, 1] == t / 10)).item()
    for d, t in m[:, 0, 0, 0, :2]
]
K = read("../147-photo/width").reshape(-1, 3)[idx]
Y = a[idx, :, 3]
D = a[idx, 0, 16, None, None]
S = m[:, :, 0, :, 5:]
F = m[:, :, 1, :, 5:]
direct = D * K[:, None, :]
refl = (F - S) * D[..., None] / 50000
E = S + refl + direct[:, :, None, :]
err = abs(E.mean(2) - Y[:, None, :])

np.set_printoptions(precision=4, suppress=True)
a = read("strip").reshape(4, 6, 3, 300)
assert np.all(a > 0)
x = a[:, :, :, :200] / a[:, :, :, 220:].mean(3, keepdims=True)
peak = 490 + x.argmax(3)
print("real base -Y +Y -X +X", peak[:, :, 1])
diff = abs(peak[:, 1:] - peak[:, :1])
choice = diff[0, :, 1].argmin()
print("pick", choice)
v = np.maximum(0, x - 1)
width = v.sum(3) / v.max(3)
ev = abs(np.log2(x[:, 1:] / x[:, :1]))
print("central peak, maximum, width, EV, 3 bands peak, lux MAE, reflected seat2")
print(
    np.c_[
        diff[1:, :, 1].mean(0),
        diff[1:, :, 1].max(0),
        abs(width[1:, 1:, 1] - width[1:, :1, 1]).mean(0),
        ev[1:, :, 1].mean((0, 2)),
        diff[1:].mean((0, 2)),
        err[1:].mean((0, 2)),
        refl[1:, :, :, 1].mean((0, 2)),
    ]
)
print("min max peak", peak.min(), peak.max())
print("positions by band", peak[1:, [0, 1, choice + 1]])
print("seed delta", abs(E[1:, :, 0] - E[1:, :, 1]).max((0, 2)))
edge = read("edge").reshape(4, 6, 111)
for k in [4, 8, 16]:
    g = edge[:, :, 2 * k :] - edge[:, :, : -2 * k]
    left = -55 + k + g.argmax(2)
    distance = peak - left[:, :, None]
    print(k, left[:, [0, 1]], abs(distance[1:, 1:] - distance[1:, :1]).mean((0, 2)))
shift = peak[0, 0, 1] - peak[0, 1, 1]
print(
    "calibration shift and residual MAE",
    shift,
    abs(peak[1:, 1] + shift - peak[1:, 0]).mean(),
)
assert choice == 4 and np.max(abs(peak[:, :, 1][:, 1:] - peak[:, 1:2, 1])) <= 1
assert diff[1:, choice, 1].mean() < diff[1:, 0, 1].mean()
print(
    "left edge relative step",
    ((edge[:, :2, 2:] - edge[:, :2, :-2]).max(2) / edge[:, :2].mean(2)),
)
print("mean over 3 bands at baseline", diff[1:, 0].mean())
assert np.all(diff[1:, :, 1] >= 10)
assert np.all(err[1:, choice].mean() > err[1:, 0].mean())
assert abs(peak[1:, 1] + shift - peak[1:, 0]).mean() < diff[1:, choice].mean()
n = np.array([0.0, 0.0, 1.0])
angle = np.deg2rad(1.0)
t = np.array([np.sin(angle), 0, np.cos(angle)])


def H(v):
    return 2 * np.outer(v, v) - np.eye(3)


turn = H(t) @ H(n)
assert np.allclose(turn.T @ turn, np.eye(3))
assert np.isclose(np.linalg.norm(turn - np.eye(3), 2), 2 * np.sin(angle))
print("max angular difference deg", np.rad2deg(np.arccos(n @ turn @ n)))
