from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


d, h, dt, c, peak = read("sky").T
a = read("../145-disk/audit").reshape(-1, 3, 42)
assert np.all(a[:, :, :2] == np.c_[d, h][:, None, :]) and max(abs(dt)) <= 5
S, F = read("../147-photo/width_indirect").T.reshape(2, -1, 3)
K = read("../147-photo/width").reshape(-1, 3)
A = a[:, 0, 8:11]
B = a[:, 0, 15:18]
assert np.all(A > 0) and np.all(c > 0)
r = B / A


def choose(n):
    idx = []
    for i, x in enumerate(c):
        others = np.flatnonzero(d != d[i])
        near = others[np.argsort(abs(np.log(c[others] / x)))[:n]]
        estimate = np.median(r[near, 1])
        idx.append(np.argmin(abs(r[i, [1, 0, 2]] - estimate)))
    return np.array([1, 0, 2])[idx]


def predict(idx):
    i = np.arange(len(d))
    return S * (A[i, idx] / A[:, 1])[:, None] + B[i, idx, None] * (K + (F - S) / 50000)


methods = [1, 0, 2, choose(5), choose(3), choose(7)]
P = np.stack([predict(j) for j in methods], axis=-1)
Y = a[:, :, 3]
err = P - Y[:, :, None]
np.set_printoptions(precision=2, suppress=True)
print("nominal -1 +1 nearest5 nearest3 nearest7")
for m in [d > 0, d != 11, *[d == x for x in np.unique(d)]]:
    print(np.unique(d[m]), abs(err[m]).mean((0, 1)))
print("bias max", err.mean((0, 1)), abs(err).max((0, 1)))
print("shift histogram", np.bincount(methods[3]))
i = np.flatnonzero((d == 11) & (h == 16)).item()
print("11th lag cap A B selected", dt[i], c[i], A[i], B[i], methods[3][i] - 1)
print(np.c_[Y[i], P[i]])
print("ratio correlations", np.corrcoef(np.c_[c, r].T)[0])

assert len(d) == 51 and methods[3][i] == 2
assert abs(err[d == 11, :, 3]).mean() < abs(err[d == 11, :, 0]).mean()
assert abs(err[d != 11, :, 3]).mean() > abs(err[d != 11, :, 0]).mean()
assert np.allclose(P[:, :, 0], S + B[:, 1, None] * (K + (F - S) / 50000))
print("FHD RGB", read("rgb").mean(1))
print("direct, secondary sky, secondary solar")
for j in [1, 2]:
    print(
        np.c_[K[i] * B[i, j], S[i] * A[i, j] / A[i, 1], (F[i] - S[i]) * B[i, j] / 50000]
    )
