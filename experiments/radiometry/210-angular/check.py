from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../208-days/d100").reshape(-1, 3, 7)
b = read("../208-days/b100").reshape(-1, 2, 8)
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[:, 0, :2]
    ]
)
day = a[:, 0, 0]
w = read("../209-sync/weather").reshape(-1, 9, 6)
s = read("../209-sync/b100").reshape(b.shape)
assert np.allclose(s[:, :, :4], b[:, :, :4]) and not s[:, :, 4].any()
assert np.allclose(w[:, 3:6], read("../191-cloud/weather").reshape(-1, 3, 6))
assert np.allclose(w[:, 4, 4:], b[:, 0, 3:5])
D = a[:, :, 3] * b[:, 0, 4, None]
S = s[:, :, 5:].mean(1)
F = b[:, :, 5:].mean(1) - S
r = w[:, :, 4:] / w[:, 4:5, 4:]
P = (
    r[:, :, 0, None] * S[:, None, :] + r[:, :, 1, None] * (D + F)[:, None, :]
).transpose(1, 0, 2)
assert np.allclose(P[4], D + b[:, :, 5:].mean(1))
train = day <= 12
test = ~train
i = np.flatnonzero((day == 13) & (a[:, 0, 1] == 16.8)).item()


def interp(x):
    j = min(int(np.floor(x + 4)), 7)
    return P[j] + (x + 4 - j) * (P[j + 1] - P[j])


def fit(mask, radius, y=Y):
    options = []
    for j in range(4 - radius, 4 + radius):
        slope = (P[j + 1] - P[j])[mask]
        diff = (y - P[j])[mask]
        nz = slope != 0
        roots = diff[nz] / slope[nz]
        weights = abs(slope[nz])
        order = np.argsort(roots)
        k = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        x = j - 4 + (np.clip(roots[order[k]], 0, 1) if len(order) else 0)
        loss = abs(interp(x) - y)[mask].mean()
        options.append((loss, x))
    return min(options)


np.set_printoptions(precision=2, suppress=True)
from itertools import combinations

_, x = fit(train, 4)
z = read("b100").reshape(-1, 2, 7)

full = z[z[:, 0, 1] == -2]
assert np.all(full[:, :, 2] == [187, 188])
assert np.array_equal(full[:, 0, 0], np.arange(len(day)))
assert np.allclose(full[:, :, 3], 1)
e = z[(z[:, 0, 0] == i) & (z[:, 0, 1] >= -1)].reshape(11, 16, 7)
assert np.all(e[:, :, 2] == np.arange(187, 203))
assert np.array_equal(e[:, 0, 1], np.arange(-1, 10))
assert np.allclose(e[1:, :, 3].sum(0), 1)
parts = e[1:, :, 4:]
print("baseline delta", e[0, :2, 4:] - s[i, :, 5:])
print("closure", parts.sum(0) - e[0, :, 4:])
print(
    "sectors",
    np.c_[e[1:, 0, 3], parts.mean(1), parts.mean(1)[:, 1] / parts.mean(1)[:, 0]],
)
q = r[:, 4] + x * (r[:, 5] - r[:, 4])
new = full[:, :, 4:]
for sky in [s[:, :, 5:], new]:
    H = D[:, None, :] + b[:, :, 5:] - s[:, :, 5:]
    Z = sky * q[:, 0, None, None] + H * q[:, 1, None, None]
    err = abs(Z.mean(1) - Y)
    print(
        "sky",
        sky[i].mean(0),
        "E",
        Z[i].mean(0),
        "seed MAE",
        abs(Z - Y[:, None, :])[test].mean((0, 2)),
    )
    print(
        "train test direct dark max",
        err[train].mean(),
        err[test].mean(),
        err[test][D[test] > 0].mean(),
        err[test][D[test] == 0].mean(),
        err[test].max(),
    )
    print("ratio", sky[i, :, 1].mean() / sky[i, :, 0].mean())


np.set_printoptions(precision=5)
A = np.vstack([parts.mean(1), H[i].mean(0)])


def peak(M, y):
    candidates = []
    for ids in combinations(range(len(M)), len(y) - 1):
        U = M[list(ids)]
        _, _, V = np.linalg.svd(U)
        for n0 in [V[-1], -V[-1]]:
            p = M @ n0
            p[list(ids)] = 0
            if p.clip(0).sum() > 1e-10:
                candidates.append((y @ n0 / p.clip(0).sum(), ids, p))
    v, ids, p = max(candidates, key=lambda row: row[0])
    u = v * (p > 0)
    u[list(ids)] = np.linalg.lstsq(M[list(ids)].T, y - u @ M, rcond=None)[0]
    print("min peak", v, u)
    print("sky fraction", u[:-1] @ e[1:, 0, 3])
    print(
        "split errors",
        np.array(
            [
                u @ np.vstack([part.mean(1), H[i].mean(0)]) - Y[i]
                for part in np.split(parts, 2, axis=1)
            ]
        ),
    )
    assert np.allclose(u @ M, y) and u.min() > -1e-7 and u.max() < v + 1e-7
    return v


def max_sky(M, y, verbose=True):
    f = np.r_[e[1:, 0, 3], 0]
    feasible = []
    for ids in combinations(range(len(M)), 3):
        U = M[list(ids)]
        weights = np.linalg.solve(U.T, y)
        if weights.min() >= 0:
            feasible.append((weights @ f[list(ids)], ids, weights))
    v, ids, weights = max(feasible, key=lambda o: o[0])
    n = np.linalg.solve(M[list(ids)], f[list(ids)])
    assert np.all(M @ n >= f - 1e-9) and np.isclose(y @ n, v)
    if verbose:
        print("max sky", v, ids, weights, n)
    return v


peak(A, Y[i])
v = max_sky(A, Y[i])
for nseed in (2, 4, 8):
    values = [
        max_sky(np.vstack([part.mean(1), H[i].mean(0)]), Y[i], False)
        for part in np.split(parts, 16 // nseed, axis=1)
    ]
    print(nseed, np.round(values, 5))
assert abs(parts.sum(0) - e[0, :, 4:]).max() < 0.1
print("max closure", abs(parts.sum(0) - e[0, :, 4:]).max())
print("ring", e[-1, 0, 3], parts[-1].mean(0) / e[0, :, 4:].mean(0))
peak(np.c_[A, np.r_[e[1:, 0, 3], 0] * 1000], np.r_[Y[i], 1000])
