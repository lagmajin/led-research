from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
n = read("../199-seats/background").reshape(-1, 3, 2, 6)
t = read("../146-limb/timing")
s = read("sun")
assert np.allclose(s[:, :2], a[:, 0, :2])
w = read("../191-cloud/weather").reshape(-1, 3, 6)
stable = np.max(abs(w[:, :, 2] / w[:, 1, 2, None] - 1), axis=1) <= 0.1
sel = stable & (a[:, :2, 2] == 1).all(1)
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:6].reshape(2)
        for d, h in s[sel, :2]
    ]
)
B = np.concatenate([b[sel, :, 5:7], n[sel, 0, :, 3:5]], 1)
D = a[sel, :2, 3] * b[sel, 0, 4, None]
u = s[sel, 2:]
R = np.radians(0.266)
H = np.linalg.norm(u[:, :2], axis=1)
alpha = np.arctan2(-u[:, 1], -u[:, 0])


def bounds(r):
    span = np.arcsin(np.sin(r) / H)
    return np.tan(alpha - span), np.tan(alpha + span)


lo, hi = bounds(R)
assert np.allclose(np.linalg.norm(u, axis=1), 1)
assert np.all((lo > 0) & (hi > lo))


def ratio(x):
    return x[:, 1] / x[:, 0]


def report(bg):
    target = Y - bg
    assert np.all(target > 0)
    gap = lo * target[:, 0] - target[:, 1]
    err = gap / (1 + lo)
    print(len(err), np.sum(gap > 0), err.min(), np.median(err), err.max())
    return err


np.set_printoptions(precision=3)
print(
    "min max",
    lo.min(),
    hi.max(),
    ratio(Y - B.mean(1)).min(),
    ratio(Y - B.mean(1)).max(),
)
for j in range(4):
    report(B[:, j])
bg = B.mean(1)
err = report(bg)
required = Y[:, 0] - Y[:, 1] / lo
print("required change", np.sum(required > bg[:, 0]), np.median(required / bg[:, 0]))
T = Y - bg
print(np.c_[s[sel, :2], lo, hi, ratio(T), err, required / bg[:, 0]])
for r in [0.266, 0.5, 1, 2, 5, 10]:
    low, _ = bounds(np.deg2rad(r))
    print(r, np.sum(low > ratio(T)))
print("opposite", np.sum((D[:, 0] < T[:, 0]) & (D[:, 1] > T[:, 1])))
assert np.all((ratio(D) >= lo) & (ratio(D) <= hi))
assert np.all((D[:, 0] < T[:, 0]) & (D[:, 1] > T[:, 1]))
assert np.all(err > 0) and np.all(required > bg[:, 0])
assert np.allclose(lo * (T[:, 0] - err), T[:, 1] + err)
# Dense finite-disk check in the tangent frame.
size = 8192
idx = np.arange(size)
cos = 1 - (1 - np.cos(R)) * (idx + 0.5) / size
sin = np.sqrt(1 - cos**2)
phase = idx * np.pi * (3 - np.sqrt(5))
edge = []
for c, l, h in zip(u, lo, hi):
    e = np.cross(c, [0, 0, 1])
    e /= np.linalg.norm(e)
    q = cos[:, None] * c + sin[:, None] * (
        np.cos(phase)[:, None] * e + np.sin(phase)[:, None] * np.cross(c, e)
    )
    r = ratio(-q)
    assert r.min() >= l and r.max() <= h
    edge.extend([r.min() - l, h - r.max()])
print("angular", max(edge), size * len(u), len(edge))
for factor in [0.1, 0.25, 0.5, 1]:
    # allow nonnegative independent background variations and ±factor uncertainty
    print(
        "bg",
        factor,
        np.sum(
            lo * (Y[:, 0] - (1 + factor) * bg[:, 0]) > Y[:, 1] - (1 - factor) * bg[:, 1]
        ),
    )
print("extra differential attenuation", np.percentile(1 - ratio(T) / lo, [0, 50, 100]))
print("whole", np.sum((Y[:, 0] > D[:, 0] + bg[:, 0]) & (Y[:, 1] < D[:, 1] + bg[:, 1])))
