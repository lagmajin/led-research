"""Randomized lag assay with a hard cap and arbitrary IID reset law."""

import numpy as np

rng = np.random.default_rng(173)
alpha = 0.00083 / 2
n = 262144
cap = 12000000


def lower(n, q):
    k = np.arange(1, n + 1)
    log = np.r_[0.0, np.cumsum(np.log((n - k + 1) / k * q / (1 - q)))]
    weights = np.exp(log - log.max())
    return np.cumsum(weights / weights.sum())


print("p cutoff size power_given_quota")
for p, upper in [(0.60, 0.64), (0.21, 0.25)]:
    cdf = lower(n, (1 + upper) / (2 + upper))
    cutoff = np.searchsorted(cdf, alpha, side="right") - 1
    power = lower(n, (1 + p) / (2 + p))[cutoff]
    print(p, cutoff, cdf[cutoff], power)
    assert cdf[cutoff] <= alpha < cdf[cutoff + 1] and power > 0.95
    print("r initial mismatch_prob expected_count quota_error_bound mean_lag2")
    for r, start in [(0.05, 0), (0.05, 0.05), (0.05, 1), (0.001, 0)]:
        transition = p * np.eye(2) + (1 - p) * np.tile([1 - r, r], (2, 1))
        reset = np.array([1 - start, start])
        m1, m2 = [
            reset @ (mat * (1 - np.eye(2))) @ np.ones(2)
            for mat in (transition, transition @ transition)
        ]
        assert np.isclose(m2, (1 + p) * m1)
        m = (m1 + m2) / 2
        mu = cap * m
        var = mu * (1 - m)
        bound = var / (var + (mu - n) ** 2)
        assert bound < 0.001
        x = rng.random(500000) < start
        y = np.where(rng.random(x.size) < p, x, rng.random(x.size) < r)
        z = np.where(rng.random(x.size) < p, y, rng.random(x.size) < r)
        lag2 = rng.random(x.size) < 0.5
        keep = np.where(lag2, z, y) != x
        q = lag2[keep].mean()
        print(f"{r} {start} {m:.6f} {mu:.0f} {bound:.3g} {q:.6f}")
        assert abs(q - (1 + p) / (2 + p)) < 3 / np.sqrt(keep.sum())
print("all triples, randomized, saved %", 12 * cap, 10 * cap, 100 / 6)
