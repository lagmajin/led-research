"""Select the common outdoor diffuse scale on March 9 only."""

from pathlib import Path
import numpy as np


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


r = read("regions").reshape(4, 4, 3, 5, 10)
a = read("meter").reshape(4, 4, 2, 2, 8)
key = r[:, 0, 0, 0, :2]
gains = r[0, :, 0, 0, 2]
assert np.all(a[..., :2] == key[None, :, None, None, :])
assert np.all(a[..., 2] == gains[:, None, None, None])
assert np.all(a[..., 3] == np.array([0, 50000])[:, None]) and np.all(
    a[..., 4] == [142, 153]
)
assert (
    np.all(r[..., 4] == np.arange(5))
    and np.all(r[..., 5] > 0)
    and np.all(np.isfinite(r))
)
assert np.allclose(r[..., 6], r[:, :1, :, :, 6]) and np.allclose(
    r[..., 7], r[:, :, :1, :, 7]
)
assert np.all(r[..., 3] == np.array([0, -8, 8])[:, None])
score = r[:, :, :, 1:3, 8].mean(3)
assert key[0, 0] == 9
j = score[0, :3, 0].argmin()
np.set_printoptions(precision=5, suppress=True)
print("gains and selection", gains, gains[j])
print("by day", score[:, :, 0])
print("test mean at dx 0,-8,8", score[1:].mean(0))
print("test by region, measured/base/selected ratios, base/selected EV and codes")
print(
    np.c_[
        r[1:, 0, 0, :, 6].mean(0),
        *[r[1:, i, 0, :, k].mean(0) for k in (7, 8, 9) for i in [0, j]],
    ]
)
audit = read("../145-disk/audit").reshape(-1, 3, 42)
ix = np.array(
    [
        np.flatnonzero((audit[:, 0, 0] == day) & (audit[:, 0, 1] == t / 10)).item()
        for day, t in key
    ]
)
K = read("../147-photo/width").reshape(-1, 3)[ix]
D = audit[ix, 0, 16]
S = a[:, :, 0, :, 5:]
B = (a[:, :, 1, :, 5:] - S) * D[None, :, None, None] / 50000
E = S + B + (K * D[:, None])[:, None, :]
Y = audit[ix, :, 3]
err = abs(E.mean(2) - Y)
print(
    "lux MAE all held-out, by seat", np.c_[err[:, 1:].mean((1, 2)), err[:, 1:].mean(1)]
)
print(
    "seat1 day, measured base selected",
    np.c_[key[:, 0], Y[:, 0], E[0, :, :, 0].mean(1), E[j, :, :, 0].mean(1)],
)
delta = E[j, 1:] - E[0, 1:]
print(
    "mean lux increase by seat, max change across seeds",
    delta.mean((0, 1)),
    abs(delta[:, 0] - delta[:, 1]).max(),
)


choice = gains[r[0, :3, 0, :3, 8].argmin(0)]
assert np.array_equal(choice, [1.0, 1.5, 1.5]) and j == 2
print("day9 independent choices", choice)
print("independent ratio EV RGB by region", r[1:, 3, 0, :, 7:].mean(0))
print("all 3 regions EV", r[1:, :, 0, :3, 8].mean((0, 2)))
assert np.all(score[1:, j].mean(0) < score[1:, 0].mean(0))
assert score[3, j, 0] > score[3, 0, 0]
assert np.all(delta > 0)
