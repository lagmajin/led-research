"""State-dependent delay scheduling for synthetic xenon resets."""

import numpy as np

rng = np.random.default_rng(174)
p, r = 0.64, 0.05
n, cutoff = 262144, 162015
target = (1 + p) / (2 + p)
k = np.arange(1, n + 1)


def certify(q):
    logs = np.r_[0.0, np.cumsum(np.log((n - k + 1) / k * q / (1 - q)))]
    w = np.exp(logs - logs.max())
    return w[: cutoff + 1].sum() / w.sum()


print("P(long|miss) q apparent_p false_pass corrected_pass saved_percent")
for b in (0.49, 0.50, 0.51):
    prob = np.array([[b, 1 - b], [1 - b, b]])
    mismatch = np.outer([r, 1 - r], [1 - p, 1 - p**2])
    c = prob.min()
    raw, balanced = [0.5 * (mismatch * a).sum(0) for a in (prob, c)]
    q = raw[1] / raw.sum()
    h = balanced[1] / balanced.sum()
    assert np.isclose(h, target) and certify(h) <= 0.000415
    if b == 0.49:
        assert certify(q) > 0.99
    # Draw the initial group first, then discard before simulating transitions.
    cost = 4 + 12 * c
    saved = 100 * (1 - cost / 10)
    print(f"{b} {q:.7f} {q/(1-q)-1:.6f} {certify(q):.8g} {certify(h):.8g} {saved:.2f}")
    x = rng.integers(2, size=1000000)
    lag = (rng.random(x.size) < prob[x, 1]).astype(int)
    keep = rng.random(x.size) < c / prob[x, lag]
    y = np.where(rng.random(x.size) < p, x, rng.random(x.size) < r)
    z = np.where(rng.random(x.size) < p, y, rng.random(x.size) < r)
    diff = np.where(lag, z, y) != x
    for mask, expected in [(diff, q), (diff & keep, h)]:
        assert abs(lag[mask].mean() - expected) < 3 / np.sqrt(mask.sum())
    assert abs(4 + 4 * (keep * (1 + lag)).mean() - cost) < 0.02
print("relative accepted count", 2 * 0.49, "cost per accepted relative", 9.88 / 9.8)
