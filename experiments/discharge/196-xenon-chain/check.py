"""Skewed xenon shot probabilities at equal mean and autocovariance."""

import numpy as np

rng = np.random.default_rng(196)
q, e, limit = 0.610539221, 0.001, 0.0003735


def params(p, r):
    pi = np.array([p, 1 - p])
    v = q + e * np.array([-np.sqrt((1 - p) / p), np.sqrt(p / (1 - p))])
    P = r * np.eye(2) + (1 - r) * pi
    assert np.all((v > 0) & (v < 1)) and P.min() >= 0
    assert abs(pi @ v - q) < 1e-14 and abs(pi @ (v - q) ** 2 - e**2) < 1e-16
    np.testing.assert_allclose(P @ (v - q), r * (v - q), atol=1e-15)
    return pi, v, P


def law(m, b, p, r):
    pi, v, P = params(p, r)
    n = m * b
    assert b > 0 and b & (b - 1) == 0
    size = 1 << n.bit_length()
    z = np.exp(-2j * np.pi * np.arange(size // 2 + 1) / size)
    L, H = [(1 + a * (z - 1)) ** m for a in v]
    f = pi[0] * L + pi[1] * H
    t, d = P[0, 0] * L + P[1, 1] * H, r * L * H
    for _ in range(b.bit_length() - 1):
        f, t, d = t * f - d, t * t - 2 * d, d * d
    raw = np.fft.irfft(f, size)
    neg = -raw[raw < 0].sum()
    x = raw[: n + 1].clip(min=0)
    return x / x.sum(), neg


for p, r in rng.uniform(0.02, 0.98, (10, 2)):
    pi, v, P = params(p, r)
    direct = np.zeros(17)
    for mask in range(16):
        a = mask % 2
        f = np.array([pi[a]])
        for j in range(4):
            k = (mask >> j) & 1
            if j:
                f *= P[a, k]
            for _ in range(4):
                f = np.convolve(f, [1 - v[k], v[k]])
            a = k
        direct += f
    np.testing.assert_allclose(law(4, 4, p, r)[0], direct, atol=1e-14, rtol=0)

print("r p risk_at_symmetric_k k neg")
for r in [0.99, 0.999, 1.0]:
    for p in [0.5, 0.1, 0.9]:
        f, neg = law(64, 4096, p, r)
        c = f.cumsum()
        k = np.searchsorted(c, limit, side="right") - 1
        if p == 0.5:
            ref = k
        print(f"{r} {p} {c[ref]:.9f} {k} {neg:.2e}")
        assert c[k] + 1e-8 < limit < c[k + 1] - 1e-8 and neg < 1e-7
        if p == 0.1 and r == 1:
            assert k < ref and c[ref] > limit
