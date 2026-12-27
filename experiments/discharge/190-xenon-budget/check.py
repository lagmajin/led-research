"""Uniform Chernoff test over jump splits with a common exponential tilt."""

import numpy as np

rng = np.random.default_rng(190)
n = 262144
delta = 0.0000415
r = np.sqrt(-np.log(delta) / (2 * 2750000))
t = (np.arange(16) + 0.5) / 16
L = 0.002 * (0.125 + t)
R = L + 0.001 * (1 - np.exp(-8 * t))
p = 0.64
budget = np.log(0.000415 - delta)


def groups(j, A, B):
    b = 0.5 - r - np.r_[L[:j] + A, R[: 16 - j] + B]
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def cgf(g, s):
    return n * np.log1p(np.expm1(s) * g).mean(axis=-1)


def limit(g):
    # k <= (log M(s) - log budget_probability) / s
    lo, hi = -np.log1p(p), 0.0
    for _ in range(55):
        s = (lo + hi) / 2
        logm = cgf(g, s)
        i = np.argmax(logm)
        slope = n * np.mean(g[i] * np.exp(s) / (1 + np.expm1(s) * g[i]))
        if s * slope - logm[i] + budget > 0:
            lo = s
        else:
            hi = s
    return (cgf(g, lo).max() - budget) / lo, lo


print("J pos mean_k group_k gain_before_rounding max_grid_excess")
for J in (0.0, 0.001, 0.002, 0.004, 0.006, 0.02, 0.05):
    table = []
    excess = []
    for j in range(17):
        g = np.array([groups(j, J, 0), groups(j, 0, J)])
        a, _ = limit(g.mean(axis=1, keepdims=True))
        b, s = limit(g)
        assert b >= a - 1e-8
        grid = np.array(
            [
                groups(j, A, J - A)
                for A in np.r_[np.linspace(0, J, 101), rng.uniform(0, J, 30)]
            ]
        )
        logm = cgf(grid, s)
        excess.append(logm.max() - cgf(g, s).max())
        assert logm.max() - s * np.floor(b) <= budget + 1e-9
        table.append([a, b])
    a, b = np.max(table, axis=0)
    j = np.argmax(np.array(table)[:, 1])
    assert max(excess) < 1e-9
    print(f"{J:.3f} {j} {int(a)} {int(b)} {b - a:.6f} {max(excess):.2e}")
    if J == 0.004:
        assert int(a) == 160859 and j == 8
    if J <= 0.006:
        assert int(a) == int(b)
    if J == 0.05:
        assert int(b) == int(a) + 1
