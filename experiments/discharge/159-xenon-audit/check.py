"""Partial reference audits with arbitrary dependence between stages."""

import numpy as np

q0 = 0.1081754932
alpha = 0.05
n = 512
c = 12


def pmf(size, p):
    f = np.zeros(size + 1)
    f[0] = 1
    for j in range(size):
        f[1 : j + 2] = f[1 : j + 2] * (1 - p) + f[: j + 1] * p
        f[0] *= 1 - p
    assert abs(f.sum() - 1) < 1e-12
    return f


def calibrated(m):
    return pmf(64, m)[: c + 1].sum()


def cdf(k, q, m, audit_miss=0):
    return np.convolve(
        pmf(k, q * (1 - audit_miss)), pmf(n - k, q * max(0, 1 - m))
    ).cumsum()


lo, hi = 0.0, 1.0
for _ in range(32):
    mid = (lo + hi) / 2
    if calibrated(mid) > alpha:
        lo = mid
    else:
        hi = mid
assert calibrated(hi) <= alpha < calibrated(lo)
print("m boundary lo hi calibration at hi", lo, hi, calibrated(hi))
print("audits cut main_upper next_lower good_goodpass pass_given_cal savings_pct")
results = []
for k in range(0, n + 1, 64):
    bad = cdf(k, q0, hi + 0.05)
    cut = np.flatnonzero(bad <= alpha)[-1]
    lower = cdf(k, q0, lo + 0.05)[cut + 1]
    assert lower > alpha
    good = cdf(k, 0.05, 0.15)[cut] ** 6
    overall = calibrated(0.10) ** 6 * good
    results.append(overall)
    print(
        k,
        cut,
        *[f"{x:.8f}" for x in [bad[cut], lower, overall, good, 100 * (1 - k / n)]],
    )
    if k == 384:
        rng = np.random.default_rng(159)
        sample = rng.binomial(k, 0.05, (200000, 6)) + rng.binomial(
            n - k, 0.05 * 0.85, (200000, 6)
        )
        cal = rng.binomial(64, 0.10, sample.shape)
        obs = ((sample.max(axis=1) <= cut) & (cal.max(axis=1) <= c)).mean()
        sem = np.sqrt(overall * (1 - overall) / len(sample))
        assert abs(overall - obs) < 5 * sem
        print("MC ordinary good, SEM", obs, sem)
        fail = cdf(k, 0.11, 0.25, 0.15)[cut]
        joint = min(calibrated(0.20), fail)
        print(
            "audit misses 15%, q=.11, m=.20: C B worst", calibrated(0.20), fail, joint
        )
        assert joint > alpha
print("shots incl calibration, overhead %", 64 + n, 100 * 64 / n)
assert results[0] < results[6] < results[-1]
for k in (384, 512):
    worst = cdf(k, q0, 1)
    h = np.flatnonzero(worst <= alpha)[-1]
    print("no calibration, k, cut, good", k, h, cdf(k, 0.05, 0.15)[h] ** 6)
    if k == 384:
        assert cdf(k, 0.05, 0.15)[h] ** 6 < results[6]
    else:
        assert cdf(k, 0.05, 0.15)[h] ** 6 > results[6]
