"""Deterministic timing sweep and independent read noise for experiment 143."""

import numpy as np

rng = np.random.default_rng(143)
tau = np.array([0.1, 1.0])  # ms
energy = np.array([0.45, 0.55])  # lx s
sd = 1e-4 / np.sqrt(3)
limit = 0.22  # lx s per read
t = np.array([-2, 0, 4, 6, 12, 18, 22]) / 32 - 0.0625
j = 0.010  # ms
delta = np.linspace(-j, j, 2001)


def F(x):
    return -np.expm1(-np.maximum(x, 0)[..., None] / tau) @ energy


def exposures(edges):
    return np.diff(F(edges - delta[:, None]), axis=1)


def bounds(s):
    return F(s + j), F(t[2] - j) - F(s - j)


a = -np.diff(np.exp(-np.maximum(t[:, None], 0) / tau), axis=0)
b = np.column_stack([np.diff(t**k) / k for k in (1, 2, 3)])
A = np.column_stack([a, b, np.eye(6)[:, 1]])
goal = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
w = np.linalg.solve(A.T, goal)
assert np.max(abs(A.T @ w - goal)) < 1e-12
lo, hi = j, t[2]
assert np.diff(bounds(lo))[0] > 0
for _ in range(55):
    mid = (lo + hi) / 2
    if np.diff(bounds(mid))[0] > 0:
        lo = mid
    else:
        hi = mid
s = (lo + hi) / 2
assert abs(np.diff(bounds(s))[0]) < 1e-14
grid = np.linspace(j, t[2], 10001)
assert min(np.maximum(*bounds(grid))) >= max(bounds(s)) - 1e-13
print(
    "reads split_us peak1 peak2 peak_other worst_abs_bias_pct theory_SD_pct MC_SD_pct"
)
rows = []
for split in (None, 0.0, s):
    edges = t if split is None else np.insert(t, 2, split)
    weights = w if split is None else np.insert(w, 2, 1.0)
    e = exposures(edges)
    assert np.max(abs(e @ weights - 1)) < 1e-12
    if split is not None:
        assert np.max(abs(e[:, 1] + e[:, 2] - exposures(t)[:, 1])) < 1e-15
        if split >= j:
            assert np.max(abs(e[:, 1:3].max(0) - bounds(split))) < 1e-14
    bias = np.minimum(e, limit) @ weights - 1
    sigma = sd * np.linalg.norm(weights)
    mc = rng.normal(0, sd, (200000, len(weights))) @ weights
    assert abs(mc.mean()) < 6 * sigma / np.sqrt(len(mc))
    assert abs(mc.std() / sigma - 1) < 6 / np.sqrt(2 * len(mc))
    row = [
        e[:, 1].max(),
        0 if split is None else e[:, 2].max(),
        e[:, -4:].max(),
        100 * max(abs(bias)),
        100 * sigma,
        100 * mc.std(),
    ]
    rows.append(row)
    print(
        len(weights),
        "-" if split is None else f"{split * 1000:.6f}",
        *(f"{x:.8f}" for x in row),
    )
print("limit=0.31 max excess", max(0.0, max(max(row[:3]) for row in rows) - 0.31))
print(
    "limit=0.20 robust worst_abs_bias_pct",
    100 * max(abs(np.minimum(e, 0.20) @ weights - 1)),
)
assert rows[0][3] > 1 and rows[1][3] > 1 and rows[2][3] < 1e-9
assert max(rows[2][:3]) < limit
assert np.isclose(rows[2][4] ** 2 - rows[0][4] ** 2, (100 * sd) ** 2)
assert max(max(row[:3]) for row in rows) < 0.31
assert max(abs(np.minimum(e, 0.20) @ weights - 1)) > 0.26
