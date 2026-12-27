from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../145-disk/audit").reshape(-1, 3, 42)
ex = read("../152-angular/extra")
t = read("../146-limb/timing")
keys = np.vstack([a[:, 0, :2], ex[:, :2]])
Y = np.r_[
    a[:, 1, 3],
    [t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 5].item() for d, h in ex[:, :2]],
]
D = np.r_[a[:, 0, 16], ex[:, 15]]
ang = np.array([0, 5, 10, 13, 15, 20])
q = read("direct").reshape(-1, len(ang), 7)
b = read("background").reshape(len(ang), -1, 5).transpose(1, 0, 2)
assert (
    np.all(q[:, :, 0] == ang)
    and np.all(b[:, :, 0] == ang)
    and np.all(b[:, :, 1:3] == keys[:, None, :])
)
assert np.allclose(
    q[: len(a), 0, 2], read("../170-offset/k0").reshape(-1, 9, 3)[:, 4, 1]
)
rad = np.deg2rad(ang)
K = q[:, :, 2]
fixed = q[:, 0, 4, None] * np.sin(rad) - q[:, 0, 5, None] * np.cos(rad)
bg = b[:, :, 3] + (b[:, :, 4] - b[:, :, 3]) * D[:, None] / 50000
E = bg + K * D[:, None]
approx = bg[:, :1] + fixed * D[:, None]
err = abs(E - Y[:, None])
train = (keys[:, 0] == 17) & (keys[:, 1] >= 15.9) & (keys[:, 1] <= 16.5)
test = keys[:, 0] != 17
assert train.sum() == 7
j = np.argmin(np.mean((E[train] - Y[train, None]) ** 2, 0))
np.set_printoptions(precision=3, suppress=True)
print(
    "angles, train MAE, other days MAE, max, bias, fixed approximation MAE",
    np.c_[
        ang,
        err[train].mean(0),
        err[test].mean(0),
        err[test].max(0),
        (E[test] - Y[test, None]).mean(0),
        abs(approx[test] - Y[test, None]).mean(0),
    ],
)
print("selected", ang[j])
print("day n base rotated fixed weak_count")
for d in np.unique(keys[test, 0]):
    mask = keys[:, 0] == d
    print(
        d,
        mask.sum(),
        err[mask, 0].mean(),
        err[mask, j].mean(),
        abs(approx[mask, j] - Y[mask]).mean(),
        sum(D[mask] < 10000),
    )
for mask in [
    test & (D < 10000),
    test & (D >= 10000),
    test & (q[:, 0, 1] == 1),
    test & (q[:, 0, 1] < 1),
]:
    print(
        "n base selected fixed",
        mask.sum(),
        err[mask, 0].mean(),
        err[mask, j].mean(),
        abs(approx[mask, j] - Y[mask]).mean(),
    )
for v in [(K - fixed) * D[:, None], bg - bg[:, :1], E - approx]:
    print("fixed error MAE max", abs(v[test, j]).mean(), abs(v[test, j]).max())
print(
    "17 measured, baseline, direct, rotated direct, rotated bg, total",
    np.c_[
        Y[train],
        E[train, 0],
        K[train, 0] * D[train],
        K[train, j] * D[train],
        bg[train, j],
        E[train, j],
    ],
)
assert ang[j] == 13 and np.allclose(
    K, np.sin(rad) * q[:, :, 4] - np.cos(rad) * q[:, :, 5], atol=1e-10
)
assert (
    sum(
        err[keys[:, 0] == d, j].mean() > err[keys[:, 0] == d, 0].mean()
        for d in np.unique(keys[test, 0])
    )
    == 10
)
both = (q[:, :, 1] == 1) & (q[:, 0:1, 1] == 1)
assert np.max(abs(K - fixed)[both]) < 1e-12
print("full projection max", abs(K - fixed)[both].max())
print("interpolation MAE max across held-out interior; selected angle vs measured MAE")
for wa, wb in [
    (1 - ang / 20, ang / 20),
    (np.sin(rad[-1] - rad) / np.sin(rad[-1]), np.sin(rad) / np.sin(rad[-1])),
]:
    est = bg[:, 0, None] * wa + bg[:, -1, None] * wb
    gap = abs(est - bg)[test, 1:-1]
    print(
        gap.mean(), gap.max(), abs(est[test, j] + D[test] * K[test, j] - Y[test]).mean()
    )
assert gap.mean() < abs(bg[test, 1:-1] - bg[test, :1]).mean()
print(
    "held days equal weight",
    np.mean([err[keys[:, 0] == d].mean(0) for d in np.unique(keys[test, 0])], 0),
)
print("mean diff for fixed bg", abs(bg[test, 1:-1] - bg[test, :1]).mean())
knots = [0, 2, 5]
hold = [1, 3, 4]
lin = np.array([np.interp(ang, ang[knots], b0[knots]) for b0 in bg])
gap = abs(lin[test][:, hold] - bg[test][:, hold])
print(
    "three knots MAE max, two knots same targets",
    gap.mean(),
    gap.max(),
    abs(
        (bg[:, :1] * (1 - ang / 20) + bg[:, 5:] * (ang / 20) - bg)[test][:, hold]
    ).mean(),
)
print(
    "13 predicted measured MAE",
    abs(lin[test, j] + D[test] * K[test, j] - Y[test]).mean(),
)
assert gap.max() < 200 and gap.mean() < 30
rep = read("repeat").reshape(2, -1, 5).transpose(1, 0, 2)
assert np.all(rep[:, :, :3] == b[:, [0, j], :3])
R = (
    rep[:, :, 3]
    + (rep[:, :, 4] - rep[:, :, 3]) * D[:, None] / 50000
    + K[:, [0, j]] * D[:, None]
)
print(
    "seed171 MAE, seed difference mean max",
    abs(R[test] - Y[test, None]).mean(0),
    abs(R[test] - E[test][:, [0, j]]).mean(0),
    abs(R[test] - E[test][:, [0, j]]).max(0),
)
assert np.mean(abs(R[test, 1] - Y[test])) < np.mean(abs(R[test, 0] - Y[test]))
