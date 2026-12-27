"""Independent two-state xenon drift per block. NumPy only."""

import numpy as np

rng = np.random.default_rng(194)
n = 262144
q = 0.610539221  # rounded 193 mean
eps = 0.001
beta = 0.0003735


def mass(m, p):
    i = np.arange(1, m + 1)
    x = np.r_[0, np.cumsum(np.log((m + 1 - i) / i * (p / (1 - p))))]
    f = np.exp(x - x.max())
    return f / f.sum()


def blocks(m, b, p, e):
    f = (mass(m, p - e) + mass(m, p + e)) / 2
    size = 1 << (m * b).bit_length()
    raw = np.fft.irfft(np.fft.rfft(f, size) ** b, size)
    neg = -raw[raw < 0].sum()
    z = np.maximum(raw[: m * b + 1], 0)
    return z / z.sum(), neg


for p in rng.uniform(0.1, 0.9, 16):
    lo, hi = [mass(4, p + x) for x in [-eps, eps]]
    y = np.zeros(17)
    for mask in range(16):
        z = np.ones(1)
        for i in range(4):
            z = np.convolve(z, hi if mask >> i & 1 else lo)
        y += z / 16
    np.testing.assert_allclose(y, blocks(4, 4, p, eps)[0], atol=1e-14, rtol=0)

x = np.arange(n + 1)
k0 = np.searchsorted(mass(n, q).cumsum(), beta) - 1
assert k0 == 159206
print("blocks size variance_ratio risk_at_159206 k negative_mass")
for b in [1, 2, 4, 8, 16, 64, 256, 4096, n]:
    m = n // b
    f, neg = blocks(m, b, q, eps)
    var = 1 + (m - 1) * eps**2 / (q * (1 - q))
    c = f.cumsum()
    k = np.searchsorted(c, beta, side="right") - 1
    print(f"{b} {m} {var:.7f} {c[k0]:.9f} {k} {neg:.2e}")
    assert neg < 1e-9
    assert c[k] + 1e-9 < beta < c[k + 1] - 1e-9
    assert abs(((x - n * q) ** 2 @ f) / (n * q * (1 - q)) - var) < 1e-4
    if b == n:
        assert k == k0
        assert abs(f - mass(n, q)).sum() < 1e-8
    if b == 1:
        assert k == 158992
