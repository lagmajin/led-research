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
s = read("../183-center/spots")
idx = s[:, 0].astype(int)
d = s[:, 1]
assert np.allclose(s[:, 1:3], w[idx, :2])
m = read("meter").reshape(-1, 2, 2, 8)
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


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sky_track import track

p = read("peaks")
xy = track(s[:, :3], p)


def largest(c):
    return np.stack([p[(p[:, 0] == i) & (p[:, 1] == c)][0, 2:4] for i in idx])


def adjust(x):
    return np.array([np.median((x - s[:, 7:9])[d != v], 0) for v in d])


for x in [largest(0.95), largest(0.8), largest(0.6), xy]:
    a0 = dist(x)
    a1 = dist(x - adjust(x))
    print(
        "med,p90,max",
        np.percentile(a0, [50, 90, 100]),
        np.percentile(a1, [50, 90, 100]),
        sum(a1 > 4),
    )
assert np.allclose(m[:, :, :, 3:5], adjust(xy)[:, None, None, :])


def norm(x):
    return np.linalg.norm(x, axis=-1)


bad = norm(s[:, 13:15] - s[:, 7:9]) > 35
print("bad", np.c_[d, s[:, 2], s[:, 13:15], xy, a1][bad])
j, k = np.where(
    bad[:, None]
    & bad
    & (d[:, None] == d)
    & np.isclose(s[None, :, 2] - s[:, None, 2], 0.1)
)
for obs in [s[:, 13:15], xy]:
    movement = obs[k] - obs[j]
    print("pairs", len(j), norm(movement), norm(movement - s[k, 7:9] + s[j, 7:9]))
T = D[idx, None, None] * (
    K[idx, None, :] + (b[idx, 1, :, 4:] - b[idx, 0, :, 4:]) / 50000
)
old = read("../183-center/meter").reshape(-1, 3, 2, 8)
S = np.stack([old[:, 0, :, 5:], m[:, 0, :, 5:], b[idx, 0, :, 4:], m[:, 1, :, 5:]], 1)
for e in [*(S + T[:, None]).transpose(2, 0, 1, 3), (S + T[:, None]).mean(2)]:
    err = abs(e - Y[idx, None])
    print(err.mean((0, 2)))
print(err.mean(0), err[bad].mean((0, 2)))
print("switched", sum(norm(xy - largest(0.8)) > 1))

ind = []
paths = 0
edges = 0
for v in np.unique(d):
    ns = []
    ids = np.where(d == v)[0]
    for i in ids[np.argsort(s[ids, 2])]:
        z = p[(p[:, 0] == idx[i]) & (p[:, 1] <= 0.8)]
        cost = -np.log(z[:, 4] / z[:, 4].max()) + 1.5 * (z[:, 1] == 0.6)
        ind.append((i, z[cost.argmin(), 2:4]))
        ns.append(len(z))
    paths += np.prod(ns, dtype=object)
    edges += np.dot(ns[1:], ns[:-1])
single = np.stack([v for _, v in sorted(ind)])
print(
    "single",
    np.percentile(dist(single - adjust(single)), [50, 90, 100]),
    sum(norm(xy - single) > 1),
)
print("paths,edges", paths, edges)
assert np.max(a1) < 2 and np.median(a1) < np.median(
    dist(largest(0.6) - adjust(largest(0.6)))
)
assert err[:, 1].mean() < err[:, 0].mean() and err[:, 1, 1].mean() > err[:, 0, 1].mean()
assert np.allclose(track(s[::-1, :3], p)[::-1], xy)
print("corrected", s[norm(xy - single) > 1, 1:3])
print("fold count", [(int(v), sum(d == v)) for v in np.unique(d)])
from itertools import product

z = np.where(d == 9)[0]
z = z[np.argsort(s[z, 2])][-4:]
groups = [p[(p[:, 0] == idx[t]) & (p[:, 1] <= 0.8)] for t in z]


def score(seq):
    points = np.array(seq)
    base = sum(
        -np.log(row[4] / g[:, 4].max()) + 1.5 * (row[1] == 0.6)
        for row, g in zip(seq, groups)
    )
    travel = norm(np.diff(points[:, 2:4], axis=0))
    return (
        base
        + np.square(np.maximum(0, travel - 10 * np.rint(10 * np.diff(s[z, 2])))).sum()
        / 64
    )


best = min(product(*groups), key=score)
assert np.allclose(np.array(best)[:, 2:4], track(s[z, :3], p))
print("enumerated", np.prod([len(g) for g in groups]))
