from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
n = read("../199-seats/background").reshape(-1, 3, 2, 6)
t = read("../146-limb/timing")
s = read("../202-cone/sun")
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

geo = read("geometry")
hits = read("hits").reshape(-1, 2, 2, 9)
assert np.all(hits[:, :, :, 0] == np.flatnonzero(sel)[:, None, None])
assert np.all(hits[:, :, :, 1] == [0, 1])
assert np.allclose(hits[:, :, 0, 3], a[sel, :2, 3], atol=1e-12)
print("plane difference mm", hits[:, :, :, 4].max() * 1000)
T = Y - B.mean(1)
bare = hits[:, :, 0, 2] * b[sel, 0, 4, None]
tau = T / bare
print("required", tau.min(0), np.median(tau, 0), tau.max(0), (tau > 1).sum(0))
print("passive floor", np.maximum(T - bare, 0).mean(0), np.maximum(T - bare, 0).max(0))
print("model", np.median(D / bare, 0))
print("factor", np.median(T / D, 0))
for j, plane in enumerate(geo[2::2, 0]):
    theta = np.arctan2(u[:, 2], -u[:, 0])
    span = np.arcsin(np.sin(R) / np.hypot(u[:, 0], u[:, 2]))
    dist = geo[:2, 0] - plane
    lo = geo[:2, 2] - 0.008 + (dist - [0, 0.008]) * np.tan(theta - span)[:, None]
    hi = geo[:2, 2] + 0.008 + (dist + [0, 0.008]) * np.tan(theta + span)[:, None]
    assert np.all(hits[:, :, j, 6] >= lo - 1e-4) and np.all(
        hits[:, :, j, 8] <= hi + 1e-4
    )
    print(
        "pane",
        j,
        lo.min(0),
        hi.max(0),
        "gap",
        np.min(lo[:, 1] - hi[:, 0]),
        lo[:, 1].min() - hi[:, 0].max(),
    )
    print("sample", hits[:, 1, j, 6].min() - hits[:, 0, j, 8].max())
print("count", len(u) * 2 * 2 * 8192, len(u) * 2 * 2 * 2)
for j in range(2):
    low = hits[:, :, j, 5:7]
    high = hits[:, :, j, 7:]
    gap = np.maximum(
        np.maximum(
            low[:, 0, None] - high[None, :, 1], low[None, :, 1] - high[:, 0, None]
        ),
        0,
    )
    sep = np.linalg.norm(gap, axis=2)
    print(
        "2D", j, sep.min(), np.sum(sep == 0), np.unravel_index(sep.argmin(), sep.shape)
    )
print("ranges", hits[:, :, 0, 5:7].min(0), hits[:, :, 0, 7:].max(0))
for j, plane in enumerate(geo[2::2, 0]):
    bounds = []
    for axis in [1, 2]:
        th = np.arctan2(u[:, axis], -u[:, 0])
        span = np.arcsin(np.sin(R) / np.hypot(u[:, 0], u[:, axis]))
        dist = geo[:2, 0] - plane
        slope = np.tan(th[:, None] + span[:, None] * np.array([-1, 1]))
        v = geo[:2, axis] + dist * slope[:, :, None]
        rad = 0.008 * (1 + np.abs(slope[:, :, None]) * [0, 1])
        bounds.append(v + np.array([-1, 1])[None, :, None] * rad)
    box = np.stack(bounds, -1)
    assert np.all(hits[:, :, j, 5:7] >= box[:, 0] - 1e-4) and np.all(
        hits[:, :, j, 7:] <= box[:, 1] + 1e-4
    )
    assert np.all(box[:, 1, 0].sum(1) < 7) and np.all(box[:, 0, 1].sum(1) > 7)
    print("separator", j, box[:, 1, 0].sum(1).max(), box[:, 0, 1].sum(1).min())
low, high = box[:, 0], box[:, 1]
gap = np.maximum(
    np.maximum(low[:, 0, None] - high[None, :, 1], low[None, :, 1] - high[:, 0, None]),
    0,
)
print("analytic gap", np.linalg.norm(gap, axis=2).min())
fit = np.zeros_like(T)
for day in np.unique(s[sel, 0]):
    test = s[sel, 0] == day
    fit[test] = np.median(tau[~test], 0)
for pred in [D, bare * fit]:
    err = abs(pred - T)
    print("errors", err.mean(), err.mean(0), err.max())
assert np.all((tau > 0) & (tau < 1))
assert np.all(tau[:, 0] > tau[:, 1])
assert hits[:, :, :, 4].max() < 1e-5
assert np.all(abs(T - bare * fit).mean(0) < abs(T - D).mean(0))
