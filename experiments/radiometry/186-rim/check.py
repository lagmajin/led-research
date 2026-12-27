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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sky_track import track

p = read("../184-track/peaks")
xy = track(s[:, :3], p)


def norm(x):
    return np.linalg.norm(x, axis=-1)


keep = []
secondary = []
for j, x in enumerate(xy):
    v = p[
        (p[:, 0] == idx[j])
        & (p[:, 1] == 0.6)
        & (norm(p[:, 2:4] - x) > 20)
        & (p[:, 4] >= 10)
    ]
    if len(v):
        keep.append(j)
        secondary.append(v[0, 2:4])
q = np.array(secondary) - [468, 350]
rho = norm(q)
az = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
f = read("folds").reshape(5, 51, 91)
print("angles", az.min(), az.max())
edges = 300 + np.argmax(f < 0.1, axis=2)
k = np.searchsorted(np.unique(d), d[keep])
edge = edges[k, np.rint(az).astype(int) - 115]


def report(x):
    print(np.percentile(x, [0, 50, 100]))


report(edges)
report(edge - rho)
base = read("../184-track/meter").reshape(-1, 2, 2, 8)[:, 1]
dist = norm(q - base[keep, 0, 3:5])
report(dist)
print("outside", sum(dist >= 360))
m = read("meter").reshape(-1, 4, 2, 8)
assert np.all(m[:, :, :, 0] == idx[:, None, None])
print("cells", np.unique(m[:, :, 0, 3], axis=0))
S = np.concatenate([base[:, None, :, 5:], m[:, :, :, 5:]], axis=1)
T = D[idx, None, None] * (
    K[idx, None, :] + (b[idx, 1, :, 4:] - b[idx, 0, :, 4:]) / 50000
)
for E in [*(S + T[:, None]).transpose(2, 0, 1, 3), (S + T[:, None]).mean(2)]:
    err = abs(E - Y[idx, None])
    print("mae", err.mean((0, 2)))
print("seats", err.mean(0))
print("change", (E - E[:, :1]).mean(0))
print(
    "with",
    err[keep].mean((0, 2)),
    "without",
    err[~np.isin(np.arange(len(idx)), keep)].mean((0, 2)),
)
print(
    "days", sum(err[d == v].mean((0, 2)) < err[d == v, 0].mean() for v in np.unique(d))
)

assert np.all((az >= 115) & (az <= 165))
assert np.all((edges >= 359) & (edges <= 361)) and np.all(rho < edge)
assert np.all(m[:, :, :, 2] == [176, 177]) and np.all(
    m[:, :, :, 1] == np.array([345, 350, 355, 360])[None, :, None]
)
assert np.all(m[:, 3, :, 3] == 0)
print("horizon angle")
report(np.degrees(np.arcsin(1 - (dist / 360) ** 2)))
print("profile at candidates")
report(f[k, np.rint(az).astype(int) - 115, np.rint(rho).astype(int) - 300])
print("repeat", abs(S[:, 4] - S[:, 0]).max())
r = norm(xy[keep] - [468, 350] - base[keep, 0, 3:5])
e = []
for day0 in np.unique(d):
    mask = d[keep] == day0
    pred = np.stack(
        [
            edge[mask],
            edge[mask] - np.mean((edge - rho)[~mask]),
            np.full(mask.sum(), 360.0),
            np.full(mask.sum(), dist[~mask].mean()),
            np.polyval(np.polyfit(r[~mask], dist[~mask], 1), r[mask]),
        ],
        1,
    )
    true = np.stack([rho[mask]] * 2 + [dist[mask]] * 3, 1)
    e.extend(abs(pred - true))
print("radial MAE", np.mean(e, 0))
print(
    "edge cuts",
    np.percentile(300 + np.argmax(read("profiles") < 0.1, axis=1), [0, 50, 100]),
)
print("savings", len(idx) * 4 * 2, len(idx) * 3 * 2)
assert abs(S[:, 4] - S[:, 0]).max() < 0.2
reuse = read("reuse").reshape(m.shape)
assert np.array_equal(reuse[:, 3, :, 5:], base[:, :, 5:])
assert np.allclose(m[:, :, :, :5], reuse[:, :, :, :5])
print("max repeat", abs(reuse[:, :, :, 5:] - m[:, :, :, 5:]).max())
assert np.mean(e, 0)[4] < np.mean(e, 0)[1]
assert err[:, 1].mean() > err[:, 0].mean()
