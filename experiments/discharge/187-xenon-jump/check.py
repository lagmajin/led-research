"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(187)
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
boundary = v * (left[-1] - right[0])
print("all pre jump threshold", boundary)
print("jump split cutoff bound flat")
for jump in [0, 0.0005, 0.001, 0.0015, 0.002]:
    post = right + jump / v
    pool = np.r_[left, post]
    j = int((np.argsort(pool, kind="stable")[:16] < 16).sum())
    assert (j == 16) == (jump >= boundary)
    best = np.sort(pool)[:16]
    for m in range(17):
        d = np.sort(np.r_[left[:m], post[:16-m]])
        assert np.all(best <= d)
        if m == j:
            assert np.array_equal(best, d)
    for m in sorted({12, j}):
        d = np.r_[left[:m], post[:16-m]]
        k, bound = cutoff(d)
        print(jump, m, k, f"{bound:.8f}", f"{flat[k]:.7f}")
        assert bound < alpha
        if m == 12:
            old = k
    assert k >= old
    if jump == 0:
        original = k
    if jump == 0.002:
        stale = dist(q(0.64, 0.5 - r - v * np.r_[left[:12], post[:4]]))[original]
        mc = (rng.binomial(n, q(0.60, 0.5), 200000) <= k).mean()
        print("stale, MC", stale, mc)
        assert stale > alpha and abs(mc-flat[k]) < 0.005
print("CDF evaluations for five cases", 17*5, 5)
