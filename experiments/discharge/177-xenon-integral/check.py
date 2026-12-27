"""Grouped integration with monotone bounds, fixed xenon simulation."""

import numpy as np

rng = np.random.default_rng(177)
n, alpha = 262144, 0.000415
radius = 2304
tail = 2 * np.exp(-2 * radius**2 / n)
assert tail < 1e-16


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def law(N, prob, half):
    center = round(N * prob)
    k = np.arange(center - half, center + half + 1)
    diff = np.log((N + 1 - k[1:]) / k[1:] * (prob / (1 - prob)))
    logs = np.r_[0, np.cumsum(diff)]
    weights = np.exp(logs - logs.max())
    return k, weights / weights.sum()


def cutoff(L, beta):
    k, w = law(n, q(0.64, L), radius)
    c = np.cumsum(w)
    j = np.searchsorted(c, beta, side="right") - 1
    assert 0 <= j < len(c) - 1 and c[j] + 1e-12 < beta < c[j + 1] - 1e-12
    return k[j]


alt, mass = law(n, q(0.60, 0.5), radius)
cdf = np.r_[0, np.cumsum(mass)]


def power(t):
    return cdf[np.searchsorted(alt, t, side="right")]


print("M blocks f floor mean_lo mean_hi omitted_mass_bound")
for M in [250000, 4000000]:
    k, weights = law(M, 0.5, int(5 * np.sqrt(M)))
    starts = np.arange(0, len(k), int(np.sqrt(M) / 100))
    ends = np.r_[starts[1:] - 1, len(k) - 1]
    W = np.add.reduceat(weights, starts)
    omitted = 2 * np.exp(-50) + 2 * tail
    scores = []
    for f in [0.01, 0.1, 0.5, 0.9]:
        eps = np.sqrt(-np.log(f * alpha) / (2 * M))
        beta = alpha * (1 - f)

        def t(h):
            return cutoff(h - eps, beta)

        floor = 0.99 * power(t(0.5 - np.sqrt(-np.log(0.01) / (2 * M))))
        thresholds, upper = [
            np.array([t(i / M) for i in k[idx]]) for idx in [starts, ends]
        ]
        lo, hi = W @ power(thresholds), W @ power(upper)
        assert floor < lo <= hi and hi - lo < 0.005
        counts = rng.binomial(n, q(0.60, 0.5), 200000)
        cal = rng.binomial(M, 0.5, 200000)
        # Bound the simulated acceptance using the first threshold per block.
        idx = np.searchsorted(k[starts], cal, side="right") - 1
        assert np.all((idx >= 0) & (cal <= k[-1]))
        assert abs(np.mean(counts <= thresholds[idx]) - lo) < 0.005
        print(M, len(W), f, f"{floor:.8g}", f"{lo:.8f}", f"{hi:.8f}", f"{omitted:.2g}")
        scores.append((lo, hi))

    best = 2 if M == 250000 else 1
    assert scores[best][0] > max(h for j, (_, h) in enumerate(scores) if j != best)
    print("cutoff evaluations", M + 1, 2 * len(W))
