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
center = np.array([468, 350]) + np.median(read("../184-track/meter")[:, 3:5], axis=0)
u = xy[keep] - center
r = norm(u)
proj = ((secondary - center) * u).sum(1) / r
fit = np.polyfit(r, proj, 1)
keys = read("keys")
v = read("peaks")
x = track(keys[:, :3], v) - center
pairs = []
for j, z in enumerate(x):
    sec = v[
        (v[:, 0] == j)
        & (v[:, 1] == 0.6)
        & (norm(v[:, 2:4] - center - z) > 20)
        & (v[:, 4] >= 10)
    ]
    if len(sec):
        pairs.append([j, *sec[0, 2:4]])
q = np.array(pairs)
ids = q[:, 0].astype(int)
y = q[:, 1:] - center
unit = x[ids] / norm(x[ids])[:, None]
rad = (y * unit).sum(1)
cross = norm(y - unit * rad[:, None])
new = ~np.isin(keys[:, 1], d)
alt = np.degrees(np.arcsin(keys[:, 5]))
print(
    "train",
    np.degrees(np.arcsin(s[keep, 6])).min(),
    np.degrees(np.arcsin(s[keep, 6])).max(),
    fit,
)
print("test", len(keys), alt.min(), alt.max(), new.sum(), keys[:, 7].sum())
pred = np.polyval(fit, norm(x[ids]))
print("pairs", len(y), sum(rad < 0), sum(new[ids]), sum((rad < 0) & new[ids]))
for sel in [rad < 0, rad > 0]:
    print(
        "med cross,radial error,xy error",
        np.median(cross[sel]),
        np.median(abs(rad - pred)[sel]),
        np.median(norm(y - unit * pred[:, None])[sel]),
    )
a = read("direct").reshape(-1, 3, 4)
b = read("background").reshape(-1, 2, 8)
Y = np.array(
    [
        t[(t[:, 0] == dd) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for dd, h in keys[:, 1:3]
    ]
)
assert np.allclose(a[:, :, 0:2], keys[:, None, 1:3])
assert np.array_equal(b[b[:, 0, 1] == 1, 0, 0], ids)
B = b[b[:, 0, 1] == 0]
C = B.copy()
C[ids] = b[b[:, 0, 1] == 1]
assert np.all(B[:, :, 2] == [187, 188])
for mask in [np.arange(len(keys)), ids, ids[rad < 0], ids[rad > 0], ids[new[ids]]]:
    for arr in [B, C]:
        E = arr[:, :, 5:].mean(1) + arr[:, 0, 4, None] * a[:, :, 3]
        err = abs(E - Y)
        print(len(mask), err[mask].mean(0), err[mask].mean())
print("nonzero direct", (a[:, :, 3] > 0).sum(0))
neg = rad < 0
train = neg & ~new[ids]
test = neg & new[ids]
r2 = norm(x[ids])
for coef in [np.array([0, rad[train].mean()]), np.polyfit(r2[train], rad[train], 1)]:
    pe = norm(y - unit * np.polyval(coef, r2)[:, None])
    print("negative", sum(train), sum(test), coef, np.median(pe[test]), pe[test].max())
print("altitudes", alt[ids][neg].min(), alt[ids][neg].max())
print("raw visibility", a[:, :, 2].max(0))
assert np.all(a[:, :, 3] == 0)
assert alt.min() > np.degrees(np.arcsin(s[keep, 6])).max()
assert np.all(proj > 0) and np.any(rad < 0)
assert np.median(pe[test]) < np.median(norm(y - unit * pred[:, None])[test])
for j in [0, 1]:
    for sel in [ids, ids[new[ids]]]:
        err = np.array([abs(arr[sel, j, 5:] - Y[sel]).mean() for arr in [B, C]])
        print("seed", j, len(sel), err)
print("calls", len(keys) * 4, len(b) * 2)
