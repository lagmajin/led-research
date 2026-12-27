"""Pilot cost when two local upper bounds can fail verification."""

import numpy as np

rng = np.random.default_rng(170)
n = 4096
delta = 0.00083
eps = 0.00025


def cdf(p):
    # Ratios about the mode, to avoid underflow from (1-p)**4096.
    k = np.arange(1, n + 1)
    log = np.r_[0, np.cumsum(np.log((n - k + 1) / k * (p / (1 - p))))]
    w = np.exp(log - log.max())
    return np.cumsum(w / w.sum())


def schedule(upper):
    prod, count, events = 1.0, 0, 0
    while events < 157:
        prod *= upper[count % len(upper)]
        count += 1
        if prod <= eps:
            prod = 1.0
            events += 1
    return 516 + 4 * count


base = schedule([0.99])
local = schedule(np.r_[np.full(803, 0.99), 0.64, np.full(803, 0.25)])
gap = int(np.ceil(np.log(eps) / np.log(0.99)))
assert base == 516 + 4 * 157 * gap and local == 10668
print("fixed, local, gap, saved", base, local, gap, base - local)
prob = 1.0
print("upper cutoff boundary next nominal")
for u, p in [(0.64, 0.60), (0.25, 0.21)]:
    f = cdf(u)
    k = np.flatnonzero(f <= delta / 2)[-1]
    assert f[k] <= delta / 2 < f[k + 1]
    print(u, k, f[k], f[k + 1], cdf(p)[k])
    prob *= cdf(p)[k]
    draws = rng.binomial(n, p, 100000)
    assert abs(np.mean(draws <= k) - cdf(p)[k]) < 0.003

print("pass", prob)
for cost in [2 * 8 * n, 1608 * 4 * n]:
    for pairs in [1, 6]:
        benefit = pairs * prob * (base - local)
        first = int(cost // benefit) + 1
        assert (first - 1) * benefit <= cost < first * benefit
        print(
            "cost, pairs, first, previous net, net",
            cost,
            pairs,
            first,
            (first - 1) * benefit - cost,
            first * benefit - cost,
        )
assert 1608 * 4 * n > 6 * (base - local) > 2 * 8 * n
