"""Inclusion-exclusion on untonemapped meter values."""

from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


r = read("outdoor").reshape(8, 5, 2, 2, 8)
times = r[0, :, 0, 0, :2]
assert np.all(r[..., :2] == times[None, :, None, None, :]) and np.all(
    r[..., 2] == np.arange(8)[:, None, None, None]
)
assert np.all(r[..., 3] == np.array([0, 50000])[:, None]) and np.all(
    r[..., 4] == [142, 153]
)
v = np.vstack([read("../152-angular/vectors"), read("../152-angular/extra")[:, :15]])
idx = np.array([np.flatnonzero((v[:, :2] == t).all(1)).item() for t in times])
assert np.all(v[idx][:, [5, 9]] == 1)
D = np.r_[read("../145-disk/audit")[::3, 16], read("../152-angular/extra")[:, 15]][idx]
direct = np.c_[-v[idx, 6], -v[idx, 11], np.zeros(len(idx))] * D[:, None]
timing = read("../146-limb/timing")
Y = np.array(
    [
        timing[(timing[:, 0] == day) & (timing[:, 1] == round(h * 60)), 4:7].reshape(3)
        for day, h in times
    ]
)
S = r[:, :, 0, :, 5:]
B = (r[:, :, 1, :, 5:] - S) * D[None, :, None, None] / 50000
E = S + B + direct[None, :, None, :]


def split(e):
    c = e.copy()
    for bit in [1, 2, 4]:
        for k in range(8):
            if bit & k:
                c[k] -= c[k ^ bit]
    for k in range(8):
        assert np.allclose(
            sum(c[i] for i in range(8) if i & k == i), e[k], atol=1e-8, rtol=0
        )
    return c


C = split(E)
Z = C.mean(2)
total = E[7].mean(1)
mix = Z[[3, 5, 6, 7]].sum(0)
over = Z[[3, 5, 6]].sum(0) + 2 * Z[7]
naive = (3 * E[7] - E[6] - E[5] - E[3]).mean(1)
assert np.allclose(naive - (total - Z[0]), over)
np.set_printoptions(precision=3, suppress=True)
print("days", times)
print(
    "mean measured, total, direct, no exterior groups, ground only, buildings only, trees only, mixed, overcount"
)
print(
    np.c_[
        Y.mean(0),
        total.mean(0),
        direct.mean(0),
        Z[0].mean(0),
        Z[1].mean(0),
        Z[2].mean(0),
        Z[4].mean(0),
        mix.mean(0),
        over.mean(0),
    ]
)
print("mean outdoor sky and solar, MAE full, none, no ground, no building, no trees")
print(
    np.c_[
        (S[7] - S[0]).mean((0, 1)),
        (B[7] - B[0]).mean((0, 1)),
        abs(E[[7, 0, 6, 5, 3]].mean(2) - Y).mean(1).T,
    ]
)
print("17 measured, full, direct, none, ground, building, trees, mixed")
print(np.c_[Y[3], total[3], direct[3], Z[0, 3], Z[1, 3], Z[2, 3], Z[4, 3], mix[3]])
print(
    "min group, max group seed delta, max exterior seed delta",
    Z.min(),
    abs(C[1:, :, 0] - C[1:, :, 1]).max(),
    abs((E[7] - E[0])[:, 0] - (E[7] - E[0])[:, 1]).max(),
)
print("overcount range", over.min(), over.max())
single = E[[1, 2, 4]] - E[0]
mixed = E[7] - E[0] - single.sum(0)
assert np.allclose(mixed.mean(1), mix)
assert np.all(over > 0)
assert np.all(E[0, 3, :, 1] > Y[3, 1]) and direct[3, 1] > Y[3, 1]
assert np.all((E[7] - E[0]) > 0)
print(
    "mean overlap % of outdoor contribution",
    100 * over.mean(0) / (total - Z[0]).mean(0),
)
print("5 masks vs 8 maximum", abs(mixed - C[[3, 5, 6, 7]].sum(0)).max())
print(
    "mean background excluding outdoor paths split sky and sun",
    np.c_[S[0].mean((0, 1)), B[0].mean((0, 1))],
)
