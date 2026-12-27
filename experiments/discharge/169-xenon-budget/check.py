"""Bound schedule errors before collecting any reference observations."""

import numpy as np


def distribution(n, r, holds=None):
    a = np.zeros((2, n + 1))
    a[0, 0], a[1, 1] = 1 - r, r
    if holds is None:
        holds = np.zeros(n - 1)
    assert len(holds) == n - 1
    for z in holds:
        b = a.sum(axis=0) * (1 - z)
        a *= z
        a[0] += (1 - r) * b
        a[1, 1:] = a[1, :-1] + r * b[:-1]
        a[1, 0] = 0
    assert abs(a.sum() - 1) < 1e-12
    return a.sum(axis=0)


x, y = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
x[::5], y[::4] = distribution(421, 0.05), distribution(91, 0.0425)
good = distribution(64, 0.10)[:13].sum() * np.convolve(x, y)[:170].sum()
N = 157


def pass_rate(r, z):
    return distribution(N + 1, r, z)[:17].sum()


def certificate(eps, r):
    # Three exchangeability classes for one and two retained edges.
    def rate(*edges):
        z = np.zeros(N)
        z[list(edges)] = 1
        return pass_rate(r, z)

    f = rate()
    diffs = np.array([rate(0) - f, rate(0, 1) - f, rate(0, 2) - f])
    weights = np.array([N * eps, (N - 1) * eps**2, (N - 1) * (N - 2) / 2 * eps**2])
    tail = N * (N - 1) * (N - 2) / 6 * eps**3
    return (
        f + np.minimum(0, diffs) @ weights - tail,
        f + np.maximum(0, diffs) @ weights + tail,
    )


truth = np.r_[np.full(803, 0.99), 0.6, np.full(803, 0.21)]
upper = np.minimum(1.0, np.minimum(truth, 0.95) + 0.04)
delta = 0.00083
rng = np.random.default_rng(169)


def simulate(eps, p):
    start = 0
    z = []
    for _ in range(N):
        prod = true = 1.0
        while prod > eps:
            j = start % len(upper)
            prod *= upper[j]
            true *= p[j]
            start += 1
        z.append(true)
    assert max(z) <= eps
    for r in [0.15, 0.05]:
        lo, hi = certificate(eps, r)
        assert lo <= pass_rate(r, z) <= hi
    return 516 + 4 * start, pass_rate(0.15, z), (good * pass_rate(0.05, z)) ** 6


print("eps flashes risk_upper power_lower truth_risk truth_power")
for eps in [0.00005, 0.00014, 0.00025, 0.0004]:
    risk = delta + (1 - delta) * certificate(eps, 0.15)[1]
    power = (1 - delta) * (good * certificate(eps, 0.05)[0]) ** 6
    n, b, g = simulate(eps, truth)
    simulate(eps, rng.random(len(upper)) * upper)
    print(eps, n, risk, power, b, g)
    if eps == 0.00005:
        base = n
    if eps == 0.00025:
        assert risk < 0.05 and power > 0.8 and n < base
        print("saved, percent", base - n, 100 * (base - n) / base)
assert risk > 0.05 or power < 0.80
