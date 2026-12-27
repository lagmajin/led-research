"""Seat 2 only. No image or seat 3 fit."""

from pathlib import Path
import numpy as np


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


a = read("../145-disk/audit")[1::3]
s, f = read("../147-photo/width_indirect")[1::3].T
K = read("../147-photo/width")[1::3]
data = read("sweep")
sec = np.arange(-180, 181, 15)


def select(dw, dy):
    p = data[(data[:, 2] == dw) & (data[:, 3] == dy)].reshape(len(a), len(sec), 7)
    assert np.allclose(p[:, :, :2], a[:, None, :2]) and np.all(p[:, :, 4] == sec)
    return p[:, :, 5], p[:, :, 6]


pairs = [(0, 0), (0, -10), (0, 10), (-5, 0), (5, 0)]
V, T = [np.stack(x) for x in zip(*(select(*p) for p in pairs))]
assert np.all((V >= 0) & (V <= 1))
sky = (
    np.array([np.interp(sec, sec[::4], r) for r in a[:, 6:13]])
    * s[:, None]
    / a[:, 9, None]
)
sun = np.array([np.interp(sec, sec[::4], r) for r in a[:, 13:20]])
bounce = (f - s)[:, None] / 50000
lux = sky + sun * (T + bounce)
fixed = s[:, None] + a[:, 16, None] * (T + bounce)


def avg(x, half, step=1):
    sub = x[..., 12 - half : 13 + half : step]
    return (sub.sum(-1) - 0.5 * (sub[..., 0] + sub[..., -1])) / (sub.shape[-1] - 1)


def candidates(x):
    return np.column_stack(
        [*x[:, :, 12], *[avg(x[0], h) for h in [2, 4, 12]], x[0, :, 14], x[0, :, 10]]
    )


pred = candidates(lux)
test = a[:, 0] != 17
pick = (~test) & (a[:, 1] == 15.8)
err = abs(pred - a[:, 3, None])
old = s + a[:, 16] * (K + bounce[:, 0])
np.set_printoptions(precision=3, suppress=True)
print("max delta 147", abs(old - pred[:, 0]).max())
print("case, 17 15:48 lx, MAE17, MAE other, max other, fixed weather MAE other")
print(
    np.c_[
        np.arange(pred.shape[1]),
        pred[pick].T,
        err[~test].mean(0),
        err[test].mean(0),
        err[test].max(0),
        abs(candidates(fixed)[test] - a[test, 3, None]).mean(0),
    ]
)
print("days and count, MAE")
for day in sorted(set(a[:, 0])):
    z = a[:, 0] == day
    print(int(day), sum(z), err[z].mean(0))
print("17 visible", V[:, pick, 12].ravel())
print("crossings: day hour measured lx, first >=50% s, predicted base")
cross = (V[0, :, 0] < 0.5) & (V[0, :, -1] >= 0.5)
print(
    np.c_[
        a[cross, :2], a[cross, 3], sec[(V[:, cross] >= 0.5).argmax(2)].T, pred[cross, 0]
    ]
)
print(
    "15 vs 30s max",
    *[abs(avg(lux[0], h) - avg(lux[0], h, 2)).max() for h in [2, 4, 12]],
)

weather = sky[:, 14] + sun[:, 14] * (T[0, :, 12] + bounce[:, 0])
ablate = np.c_[old, fixed[0, :, 14], weather, pred[:, 8]]
print("17 records h measured base angle weather both visible")
print(np.c_[a[:, 1], a[:, 3], ablate, V[0, :, 12]][~test])
for z in [test, test & cross, test & ~cross]:
    print("MAE", sum(z), abs(ablate[z] - a[z, 3, None]).mean(0))
print(
    "minus one test day improvement",
    [
        (
            int(day),
            round(
                float(
                    (
                        err[test & (a[:, 0] != day), 0]
                        - err[test & (a[:, 0] != day), 8]
                    ).mean()
                ),
                2,
            ),
        )
        for day in np.unique(a[test, 0])
    ],
)
assert abs(old - pred[:, 0]).max() < 0.01
assert err[~test].mean(0).argmin() == 8
assert (
    err[test, 8].mean() < err[test, 0].mean()
    and err[a[:, 0] == 13, 8].mean() > err[a[:, 0] == 13, 0].mean()
)
assert len(a[test]) == 43 and cross.sum() == 7
assert np.allclose(
    V[0, pick, 8:].ravel()[:17], read("../150-shadow/visibility")[:17, 1]
)
