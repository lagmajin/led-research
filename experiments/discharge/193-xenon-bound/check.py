"""Shared two-state detection drift at fixed marginal probability."""

import numpy as np

rng = np.random.default_rng(193)
n = 262144
beta = 0.0003735
t = (np.arange(8) + 0.5) / 16
r = np.sqrt(-np.log(0.0000415) / (2 * 2750000))
L = 0.002 * (0.125 + t)
R = L + 0.001 * (1 - np.exp(-8 * t))
q = min(
    (1.64 * a / (1 + 0.64 * a)).mean()
    for x in [0, 0.020]
    for a in [0.05 + 0.9 * (0.5 - r - np.r_[L + x, R + (0.020 - x)])]
)


def cdf(p, m=n):
    x = np.arange(1, m + 1)
    logs = np.r_[0, np.cumsum(np.log(((m + 1 - x) / x) * (p / (1 - p))))]
    f = np.exp(logs - logs.max())
    return np.cumsum(f) / f.sum()


def threshold(f):
    k = np.searchsorted(f, beta, side="right") - 1
    assert f[k] <= beta < f[k + 1]
    return k


for p in rng.uniform(0.1, 0.9, 32):
    f = np.ones(1)
    for _ in range(20):
        f = np.convolve(f, [1 - p, p])
    np.testing.assert_allclose(f.cumsum(), cdf(p, 20), atol=1e-14, rtol=0)

k0 = threshold(cdf(q))
assert k0 == 159206
print(f"q={q:.9f}")
print("eps rho variance_ratio old_risk mixture_k robust_k")
for e in [0, 0.0001, 0.0005, 0.001, 0.002, 0.004]:
    lo = cdf(q - e)
    mix = (lo + cdf(q + e)) / 2
    rho = e**2 / (q * (1 - q))
    ratio = 1 + (n - 1) * rho
    k, safe = threshold(mix), threshold(lo)
    assert safe <= k <= k0
    assert mix[safe] <= beta
    assert (mix[k0] > beta) == (e > 0)
    print(f"{e:.4f} {rho:.3e} {ratio:.5f} {mix[k0]:.9f} {k} {safe}")
