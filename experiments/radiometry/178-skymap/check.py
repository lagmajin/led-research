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
from itertools import combinations

i = np.flatnonzero((day == 13) & (w[:, 1] == 16.8)).item()
q = read("../177-window/direct").reshape(-1, 7, 3, 5)
z = read("../177-window/background").reshape(7, 2, 2, 8)
assert np.allclose(q[:, 3, :, 4], K) and np.allclose(
    q[:, :, :, :2], w[:, None, None, :2]
)
assert np.all(q[:, :, :, 2] == np.arange(-3, 4)[None, :, None])
sky, sun = w[:, 5:].reshape(-1, 7, 2).transpose(2, 0, 1)


def predict(B, direct):
    S = B[:, 0, None, :]
    return (
        S * (sky / sky[:, 3, None])[:, :, None]
        + (direct + (B[:, 1, None, :] - S) / 50000) * sun[:, :, None]
    )


def nearest(P):

    for n in range(1, 5):
        for ids in combinations(range(len(P)), n):
            R = P[list(ids)]
            u = np.linalg.lstsq((R[1:] - R[0]).T, -R[0], rcond=1e-12)[0]
            weights = np.r_[1 - u.sum(), u]
            if min(weights) < 0:
                continue
            r = weights @ R
            if np.min((P - r) @ r) >= -1e-10:
                return np.sqrt(np.mean(r * r)), ids, weights, r
    raise AssertionError


adj = read("adjacent").reshape(-1, 2, 8)
idx = adj[:, 0, 0].astype(int)
lag = adj[:, 0, 3].astype(int)
assert np.allclose(adj[:, :, 1:3], w[idx, None, :2])
assert np.all(adj[:, :, 4] == [176, 177])


def maps(B, F):
    S = B[:, 0]
    A = np.full((len(Y), 3, 3), np.nan)
    A[:, 1] = S
    A[idx, lag + 1] = F
    return A


A = maps(b[:, :, :, 4:].mean(2), adj[:, :, 5:].mean(1))
good = np.isfinite(A).all((1, 2))
print("pairs", len(idx), good.sum())
for j in [0, 1]:
    change = adj[:, j, 5:] / b[idx, 0, j, 4:] - 1
    print(np.percentile(abs(change), [50, 95, 100], axis=0))
print("target", Y[i], A[i])
E = predict(b[:, :, :, 4:].mean(2), q[:, :, :, 4])
for mode in [0, 1]:
    U = E.copy()
    for k in range(7):
        f = (k - 3) / 6
        U[:, k] += (
            mode
            * abs(f)
            * (A[:, 0 if f < 0 else 2] - A[:, 1])
            * (sky[:, k] / sky[:, 3])[:, None]
        )
    oracle = np.array([nearest(r)[0] for r in U[good] / Y[good, None, :] - 1])
    print(mode, np.median(oracle), sum(oracle > 0.1), nearest(U[i] / Y[i] - 1)[0])
    print("weighted", U[i, -2:].T @ np.array([0.332, 0.668]))
    print("MAE", abs(U[good].mean(1) - Y[good]).mean(0))
R = E[i, 3] - A[i, 1]

assert np.all(R > 0)
for S in A[i]:
    low = max(0, np.max((0.9 * Y[i] - S) / R))
    high = np.min((1.1 * Y[i] - S) / R)
    print("feasible sun", low, high)
assert low > high and np.any(A[i, 1] > 1.1 * Y[i])
assert np.all(A[i, 2] == A[i].min(0))
for j in [0, 2]:
    f = np.linspace(0, 1, 10001)[:, None]
    S = A[i, 1] + f * (A[i, j] - A[i, 1])
    lo = np.maximum(0, ((0.9 * Y[i] - S) / R).max(1))
    hi = ((1.1 * Y[i] - S) / R).min(1)
    ok = hi >= lo
    print(j, ok.sum(), (lo - hi).min(), f[ok].min() if ok.any() else None)


# Intersect four lower bounds with three upper bounds
def interval(X, beam, eps=0.1):
    s = X[1]
    a = np.r_[0, ((1 - eps) * Y[i] - s) / beam]
    c = ((1 + eps) * Y[i] - s) / beam
    slope = (s - X[2]) / beam
    m = np.r_[0, slope][:, None] - slope
    rhs = c - a[:, None]
    assert (rhs[m == 0] >= 0).all()
    return max(0, (rhs[m < 0] / m[m < 0]).max()), min(1, (rhs[m > 0] / m[m > 0]).min())


left, right = interval(A[i], R)
print("analytic", left, right)
assert np.array_equal(ok, ((f[:, 0] >= left) & (f[:, 0] <= right)))
print("sun cap", high)
DNI = 483.311
for peak in [600, 800, 1000]:
    duration = 60 * (peak - DNI) / (peak - high * DNI)
    print(peak, duration)
    assert np.isclose((duration * high * DNI + (60 - duration) * peak) / 60, DNI)

for seed in range(2):
    X = maps(b[:, :, seed, 4:], adj[:, seed, 5:])
    beam = K[i] * D[i] + D[i] * (b[i, 1, seed, 4:] - b[i, 0, seed, 4:]) / 50000
    print(
        "seed",
        interval(X[i], beam),
        "max",
        np.min((1.1 * Y[i] - X[i].min(0)) / beam),
        X[i, 1] / Y[i],
    )
print("cost", good.sum() * 7, good.sum() * 3)

fine = read("fine").reshape(3, 4, 8)[:, :, 5:]
for X in [*fine.transpose(1, 0, 2), fine.mean(1)]:
    beam = K[i] * D[i] + X[2] - X[0]
    lo, hi = interval(np.vstack([X[0], X[:2]]), beam)
    print("fine", lo, hi, X[0] / Y[i], beam)
    assert X[0, 0] > 1.1 * Y[i, 0] and X[0, 2] > 1.1 * Y[i, 2]
    lower, upper = 0, 0.5
    for _ in range(36):
        mid = (lower + upper) / 2
        l, r = interval(np.vstack([X[0], X[:2]]), beam, mid)
        if l <= r:
            upper = mid
        else:
            lower = mid
    print("minimax", upper)
