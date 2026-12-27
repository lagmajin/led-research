"""Synthetic time-varying hold probabilities, all with mean 0.6."""

import numpy as np


def mass(n, r, hold=None):
    p = np.zeros((2, n + 1))
    p[0, 0], p[1, 1] = 1 - r, r
    if hold is None:
        hold = np.zeros(n - 1)
    assert len(hold) == n - 1
    for z in hold:
        new = (1 - z) * p.sum(axis=0)
        p *= z
        p[0] += (1 - r) * new
        p[1, 1:] = p[1, :-1] + r * new[:-1]
        p[1, 0] = 0
    assert abs(p.sum() - 1) < 1e-12
    m = p.sum(axis=0)
    assert abs(m @ np.arange(n + 1) - n * r) < 1e-10
    return m


def main(r, s):
    x, y = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
    x[::5] = mass(421, 0.109 * (1 - r))
    y[::4] = mass(91, 0.109 * (1 - s))
    return np.convolve(x, y)[:170].sum()


rng = np.random.default_rng(166)
gaps = 11 - np.diff(np.arange(158) * 120 // 157)
starts = np.r_[0, gaps.cumsum()[:-1]]
n = gaps.sum()
assert n == 1607
burst = np.r_[np.full(n // 2, 0.21), 0.60, np.full(n // 2, 0.99)]
alt = np.r_[np.tile([0.21, 0.99], n // 2), 0.60]
ordinary = mass(64, 0.28)[:13].sum()
test = main(0.18, 0.33)
print("ordinary main flashes", ordinary, test, 516 + 4 * n)
print("profile mean max mean_hold cal15 cal18 joint")
for name, p in [
    ("constant", np.full(n, 0.6)),
    ("burst", burst),
    ("alternating", alt),
    ("permuted", rng.permutation(burst)),
]:
    z = np.multiply.reduceat(p, starts)
    assert abs(p.mean() - 0.6) < 1e-12
    cal = mass(158, 0.15, z)[:17].sum()
    bad = mass(158, 0.18, z)[:17].sum()
    joint = min(ordinary, test, bad)
    print(name, p.mean(), p.max(), z.mean(), cal, bad, joint)
    if name == "burst":
        assert joint > 0.05
    else:
        assert cal < 0.05
