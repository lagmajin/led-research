"""Robust long-delay cutoff with bounded scheduling uncertainty."""
import numpy as np

rng = np.random.default_rng(175)
n, alpha, old = 262144, 0.000415, 162015
k = np.arange(1, n + 1)


def q(p, b):
    a = 0.05 + 0.90 * b
    return (1 + p) * a / (1 + p * a)


def cdf(prob):
    logs = np.r_[0.0, np.cumsum(np.log((n + 1 - k) / k * prob / (1 - prob)))]
    w = np.exp(logs - logs.max())
    return np.cumsum(w) / w.sum()


print("margin cutoff old_false robust_false worst_power unique")
for e in (0, 0.001, 0.002, 0.003, 0.004, 0.01):
    null = q(0.64, 0.5 - e)
    alt = q(0.60, 0.5 + e)
    f, g = cdf(null), cdf(alt)
    t = np.searchsorted(f, alpha, side="right") - 1
    assert f[t] <= alpha < f[t + 1]
    assert e or t == old
    if alt >= null:
        assert g[t] <= alpha
    freq = (rng.binomial(n, alt, 100000) <= t).mean()
    assert abs(freq - g[t]) < 0.01
    print(f"{e:.3f} {t} {f[old]:.8g} {f[t]:.8g} {g[t]:.8g} {null > alt}")
