"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(188)
n, budget = 262144, 2750000
alpha = 0.000415
delta = alpha / 10
time = (np.arange(16) + 0.5) / 16
z = np.exp(-2j * np.pi * np.arange(n // 2 + 1) / (n + 2))


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def dist(prob):
    prod = np.ones_like(z)
    rates, sizes = np.unique(prob, return_counts=True)
    for u, count in zip(rates, sizes):
        prod *= (1 + u * (z - 1)) ** (count * (n // 16))
    mass = np.fft.irfft(prod, n + 2)
    assert abs(mass.sum() - 1) < 1e-10 and abs(mass[mass < 0].sum()) < 1e-8
    return np.cumsum(mass)


def binom(u):
    k = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log((n + 1 - k) / k) + np.log(u / (1 - u)))]
    pmf = np.exp(logs - logs.max())
    return np.cumsum(pmf / pmf.sum())


flat = binom(q(0.60, 0.5))
assert np.max(abs(flat - dist(np.full(16, q(0.60, 0.5)))[: n + 1])) < 1e-8

r = np.sqrt(-np.log(delta) / (2 * budget))


def cutoff(distance):
    tail = dist(q(0.64, 0.5 - r - 0.002 * distance))
    k = np.flatnonzero(tail >= alpha - delta - 1e-8)[0] - 1
    assert tail[k] + 1e-8 < alpha - delta < tail[k + 1]
    return k, tail[k] + delta + 1e-8


v = 0.002
left = 0.125 + time
right = left - 0.5 * np.expm1(-time / 0.125)

# Index j denotes the number of observation blocks before calibration.
cuts = v * (left - right[::-1])
assert np.all(np.diff(cuts) > 0)
print("boundaries", cuts[0], cuts[-1])
for diff in np.linspace(-0.004, 0.004, 801):
    j = np.searchsorted(cuts, diff, side="right")
    costs = np.r_[v * left, v * right + diff]
    best = np.sort(costs)[:16]
    assert np.array_equal(best, np.sort(np.r_[costs[:j], costs[16 : 32 - j]]))
    for m in range(17):
        assert np.all(best <= np.sort(np.r_[costs[:m], costs[16 : 32 - m]]))
print("start end j threshold bound flat")
records = []
for start, end in [
    (0, 0.002),
    (0.001, 0.003),
    (0.002, 0.002),
    (0.003, 0.002),
    (0.005, 0.002),
]:
    j = np.searchsorted(cuts, end - start, side="right")
    d = np.r_[left[:j] + start / v, right[: 16 - j] + end / v]
    k, bound = cutoff(d)
    assert bound < alpha
    records.append((j, k))
    print(start, end, j, k, f"{bound:.8f}", f"{flat[k]:.7f}")
    if start == 0.002:
        stale = dist(q(0.64, 0.5 - r - v * (left + start / v)))[records[0][1]]
        mc = (rng.binomial(n, q(0.60, 0.5), 200000) <= k).mean()
        print("stale, MC", stale, mc)
        assert stale > alpha and abs(mc - flat[k]) < 0.005
assert records[0][0] == records[1][0] == 16 and records[0][1] > records[1][1]
assert records[-1][0] == 0 and records[2][0] == 12
print("candidate evaluations grid", 801 * 17, 801)
