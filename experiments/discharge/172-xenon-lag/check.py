"""Calibrate persistence by conditioning on a first switch in a stationary triple."""

import numpy as np

rng = np.random.default_rng(172)
p = np.array([0.60, 0.21])
u = np.array([0.64, 0.25])
alpha = 0.00083 / 2


def switch(r, p):
    return 2 * r * (1 - r) * (1 - p)


def cdf(n, q):
    k = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log((n - k + 1) / k * q / (1 - q)))]
    mass = np.exp(logs - logs.max())
    return np.cumsum(mass / mass.sum())


def test(n, a, b):
    # Count agreements in the second transition, conditional on a first switch.
    f = cdf(n, (1 + b) / 2)
    k = np.flatnonzero(f <= alpha)[-1]
    assert f[k] <= alpha < f[k + 1]
    return int(k), cdf(n, (1 + a) / 2)[k]


other = 1 - switch(0.05, p) / (2 * 0.15 * 0.85)
assert np.allclose(switch(0.15, other), switch(0.05, p))
print("conditional agreement: true and alias", (1 + p) / 2, (1 + other) / 2)
assert np.all(other > u)

for n in 4096 * 2 ** np.arange(6):
    res = [test(n, a, b) for a, b in zip(p, u)]
    L = max(0, sum(z[1] for z in res) - 1)
    print("accepted, cutoffs, joint lower", n, [z[0] for z in res], L)
    if L >= 0.95:
        break
assert L >= 0.95
for rate in [0.05, 0.15]:
    m = switch(rate, p)
    attempts = n / m
    full = 12 * attempts.sum()
    cost = 8 * attempts.sum() + 8 * n
    print(
        "r, full, early, saved %, positive pairs",
        rate,
        full,
        cost,
        100 * (1 - cost / full),
        int(cost / ((519244 - 10668) * L)) + 1,
    )
    assert cost < full
    for a, prob in zip(p, m):
        mat = a * np.eye(2) + (1 - a) * np.tile([1 - rate, rate], (2, 1))
        mismatch = 1 - np.eye(2)
        joint = np.array([1 - rate, rate]) @ (mat * mismatch)
        assert np.allclose(joint, prob / 2)
        assert np.isclose(joint @ np.diag(mat) / prob, (1 + a) / 2)
        x = rng.random(500000) < rate
        y = np.where(rng.random(x.size) < a, x, rng.random(x.size) < rate)
        z = np.where(rng.random(x.size) < a, y, rng.random(x.size) < rate)
        keep = x != y
        obs = (y[keep] == z[keep]).mean()
        assert abs(obs - (1 + a) / 2) < 6 * np.sqrt(0.25 / keep.sum())
# Counterexample: reset always to state 0, so a first switch forces state 1.
wrong = 1 - (1 - 0.60) * (1 - 0.05)
print("nonstationary agreement, apparent p", wrong, 2 * wrong - 1)
assert not np.isclose(2 * wrong - 1, 0.60)
