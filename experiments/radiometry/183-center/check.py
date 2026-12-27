from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../176-seats/direct").reshape(-1, 3, 4)
b = read("../176-seats/background").reshape(-1, 2, 2, 7)
w = read("../173-direction/minutes")
t = read("../146-limb/timing")
assert np.allclose(a[:, :, :2], w[:, None, :2]) and np.allclose(
    b[:, :, :, :2], w[:, None, None, :2]
)
day = w[:, 0]
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in w[:, :2]
    ]
)
V, K = a[:, :, 2], a[:, :, 3]
D = w[:, 12]
np.set_printoptions(precision=3, suppress=True)
s = read("spots")
idx = s[:, 0].astype(int)
d = s[:, 1]
assert np.allclose(s[:, 1:3], w[idx, :2])
m = read("meter").reshape(-1, 3, 2, 8)
assert np.all(m[:, :, :, 0] == idx[:, None, None]) and np.all(
    m[:, :, :, 2] == [176, 177]
)


def invert(xy):
    x, y = (xy - [468, 350]).T
    z = 1 - (x * x + y * y) / 360**2
    phi = np.arctan2(y, x) + np.radians(69)
    t = np.sqrt(1 - z * z)
    return np.c_[t * np.cos(phi), t * np.sin(phi), z]


truth = s[:, 4:7]
assert np.allclose(invert(s[:, 7:9]), truth)


def dist(xy):
    return np.degrees(np.arccos(np.clip((invert(xy) * truth).sum(1), -1, 1)))


for col in [19, 22, 25, 28, 10, 16, 13]:
    obs = s[:, col : col + 2]
    residual = obs - s[:, 7:9]
    delta = np.array([np.median(residual[d != v], axis=0) for v in d])
    before, after = dist(obs), dist(obs - delta)
    print(
        col,
        delta.min(0),
        delta.max(0),
        np.percentile(before, [50, 90, 100]),
        np.percentile(after, [50, 90, 100]),
        (after < before).sum(),
    )
assert np.allclose(m[:, :, :, 3:5], delta[:, None, None, :])
print("outliers", np.c_[d, s[:, 2], s[:, 15], before, after][after > 4])
print("target", before[idx == 97], after[idx == 97])
S = np.concatenate([b[idx, 0, None, :, 4:], m[:, :, :, 5:]], axis=1)
T = D[idx, None, None] * (
    K[idx, None, :] + (b[idx, 1, :, 4:] - b[idx, 0, :, 4:]) / 50000
)
E = S + T[:, None]
for e in [*E.transpose(2, 0, 1, 3), E.mean(2)]:
    err = abs(e - Y[idx, None])
    print("mae", err.mean((0, 2)))
print("seats", err.mean(0))
print("other", err[d != 13].mean((0, 2)))
print("target sky", S[idx == 97].mean(2))
for v in np.unique(d):
    print(v, err[d == v].mean((0, 2)))


alt = read("alt").reshape(-1, 2, 2, 8)
delta80 = np.array([np.median((s[:, 10:12] - s[:, 7:9])[d != v], axis=0) for v in d])
assert np.allclose(alt[:, :, :, 3:5], delta80[:, None, None, :])
err80 = abs((alt[:, :, :, 5:] + T[:, None]).mean(2) - Y[idx, None])
print("80", err80.mean((0, 2)), err80.mean(0))
ref = read("../181-acceptance/meter").reshape(-1, 2, 2, 8)[:, 1, :, 5:]
print("repeat", abs(S[:, 1] - ref).max())
assert abs(S[:, 1] - ref).max() < 1
assert np.median(after) < np.median(before) and np.max(after) > np.max(before)
assert err[:, 3].mean() < err[:, 0].mean()
print("edge", sum(np.linalg.norm(residual, axis=1) > 40))
tight = read("tight").reshape(-1, 2, 2, 8)
shift = np.array([np.median((s[:, 19:21] - s[:, 7:9])[d != v], axis=0) for v in d])
assert np.allclose(tight[:, :, :, 3:5], shift[:, None, None, :])
assert np.all(dist(s[:, 19:21] - shift) < dist(s[:, 19:21]))
te = abs((tight[:, :, :, 5:] + T[:, None]).mean(2) - Y[idx, None])
print("tight", te.mean((0, 2)), te.mean(0))
print("cost", len(d) * 2, len(np.unique(d)) * 2)
dates, inverse = np.unique(d, return_inverse=True)
cache = np.stack([np.median((s[:, 19:21] - s[:, 7:9])[d != v], axis=0) for v in dates])
assert np.array_equal(cache[inverse], shift)
