"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(186)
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


print("G excess tau split effective_time threshold bound flat")
for gap, excess, tau in [
    (0, 0, 0.125),
    (0, 0.008, 0.125),
    (0.25, 0.008, 0.125),
    (0.25, 0.008, 0.5),
]:
    left = 0.125 + time
    elapsed = gap + time
    right = 0.125 + elapsed - (excess / 0.002) * tau * np.expm1(-elapsed / tau)
    pool = np.r_[left, right]
    j = int((np.argsort(pool, kind="stable")[:16] < 16).sum())
    best = np.sort(pool)[:16]
    for m in range(17):
        d = np.sort(np.r_[left[:m], right[: 16 - m]])
        assert np.all(best <= d)
        if m == j:
            assert np.array_equal(best, d)
    baseline = int(8 + gap * 8)
    for m in sorted({baseline, j}):
        d = np.r_[left[:m], right[: 16 - m]]
        k, bound = cutoff(d)
        print(
            gap, excess, tau, m, round(d.mean(), 7), k, f"{bound:.8f}", f"{flat[k]:.7f}"
        )
        assert bound < alpha
        if m == baseline:
            k0 = k
    if excess:
        assert k > k0
    if not gap and excess:
        stale = dist(q(0.64, 0.5 - r - 0.002 * np.r_[left[:8], right[:8]]))[161540]
        print("stale", stale)
        assert stale > alpha
        approx = 0.125 + elapsed + excess / 0.002 * tau
        print("constant excess penalty error", np.max(approx - right) * 0.002)
        assert np.all(approx >= right)
    if gap and tau == 0.125:
        mc = (rng.binomial(n, q(0.60, 0.5), 200000) <= k).mean()
        print("MC", mc)
        assert abs(mc - flat[k]) < 0.005
