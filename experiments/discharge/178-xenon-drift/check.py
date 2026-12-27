"""Bounded one-sided drift after independent calibration."""
import numpy as np

rng = np.random.default_rng(178)
n, M, alpha = 262144, 4000000, 0.000415
delta = alpha / 10
eps = np.sqrt(-np.log(delta) / (2 * M))
k = np.arange(1, n + 1)
log_ratio = np.log((n + 1 - k) / k)


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def cdf(p, b):
    prob = q(p, b)
    logs = np.r_[0, np.cumsum(log_ratio + np.log(prob / (1 - prob)))]
    mass = np.exp(logs - logs.max())
    assert abs((mass[1:] @ k) / mass.sum() - n * prob) < 1e-5
    return np.cumsum(mass / mass.sum())


def cutoff(h, drift):
    c = cdf(0.64, max(0, h - eps - drift))
    t = np.searchsorted(c, alpha - delta, side="right") - 1
    assert c[t] <= alpha - delta < c[t + 1]
    return t


base = cutoff(0.5, 0)
print("drift cutoff old_false guarded_false worst_power old_unconditional_floor")
for d in [0, 0.001, 0.002, 0.003, 0.004]:
    t = cutoff(0.5, d)
    null = cdf(0.64, 0.5 - d)
    power = cdf(0.60, 0.5 + d)[t]
    floor = 0.5 * null[base]
    assert null[t] <= alpha - delta and t <= base
    sample = rng.binomial(n, q(0.60, 0.5 + d), 300000)
    assert abs(np.mean(sample <= t) - power) < 0.004
    if d >= 0.002:
        assert floor > alpha
    print(f"{d:.3f} {t} {null[base]:.8g} {null[t]:.8g} {power:.8g} {floor:.8g}")
