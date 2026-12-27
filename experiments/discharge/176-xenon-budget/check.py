"""Independent calibration and validation for xenon timing."""

import numpy as np

rng = np.random.default_rng(176)
alpha, n = 0.000415, 262144
k = np.arange(1, n + 1)


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def cdf(prob):
    logs = np.r_[0.0, np.cumsum(np.log((n + 1 - k) / k * prob / (1 - prob)))]
    w = np.exp(logs - logs.max())
    return np.cumsum(w) / w.sum()


alt = cdf(q(0.60, 0.5))
print("M fraction lower cutoff total_bound power_floor")
for m in (250000, 4000000):
    scores = []
    for fraction in (0.01, 0.1, 0.5, 0.9):
        delta = alpha * fraction
        eps = np.sqrt(-np.log(delta) / (2 * m))
        tail = np.sqrt(-np.log(0.01) / (2 * m))
        lower = 0.5 - tail - eps
        null = cdf(q(0.64, lower))
        t = np.searchsorted(null, alpha - delta, side="right") - 1
        bound = delta + null[t]
        assert bound <= alpha < delta + null[t + 1]
        floor = 0.99 * alt[t]
        counts = rng.binomial(n, q(0.60, 0.5), 100000)
        cal = rng.binomial(m, 0.5, 100000) / m
        assert ((cal >= 0.5 - tail) & (counts <= t)).mean() >= floor - 0.005
        scores.append(floor)
        print(f"{m} {fraction} {lower:.8f} {t} {bound:.8g} {floor:.8g}")
    assert max(scores) > scores[0] and max(scores) > scores[-1]
