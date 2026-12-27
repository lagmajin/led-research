"""Tracking with a trailing calibration window, one final decision."""
import numpy as np

rng = np.random.default_rng(179)
n, M, alpha = 262144, 4_000_000, 0.000415
delta = alpha / 10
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


def margin(m, age):
    return np.sqrt(-np.log(delta) / (2 * m)) + 0.002 * age


# 16 equal batches at ages 1/16, ..., 16/16, no interim decisions.
sizes = np.arange(1, 17)
radii = margin(M * sizes / 16, (sizes + 1) / 32)
best = int(sizes[np.argmin(radii)])
assert best == 11 and radii[0] > margin(M, 1) > radii[-1] > radii[best - 1]
print("best", best, "omitted calibration samples", M * (16 - best) // 16)
print("batches margin threshold false_at_constant_b power_at_constant_b")
for r in (0, 1, 4, best, 16):
    radius = margin(M, 1) if r == 0 else radii[r - 1]
    bound = cdf(0.64, 0.5 - radius)
    t = np.searchsorted(bound, alpha - delta, side="right") - 1
    assert bound[t] <= alpha - delta < bound[t + 1]
    false = cdf(0.64, 0.5)[t]
    power = cdf(0.60, 0.5)[t]
    assert false <= alpha - delta
    estimate = np.mean(rng.binomial(n, q(0.60, 0.5), 300000) <= t)
    assert abs(power - estimate) < 0.004
    print(r, f"{radius:.9f}", t, f"{false:.8g}", f"{power:.8g}")
    if r == 0:
        old = power
    if r == best:
        assert power > old
