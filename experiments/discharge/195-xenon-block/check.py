"""A persistent symmetric two-state xenon flash model."""

import numpy as np

rng = np.random.default_rng(195)
q, e, beta = 0.610539221, 0.001, 0.0003735


def mass(m, p):
    i = np.arange(1, m + 1)
    x = np.r_[0, np.cumsum(np.log((m + 1 - i) / i * (p / (1 - p))))]
    f = np.exp(x - x.max())
    return f / f.sum()


def law(m, b, r):
    assert b > 0 and b & (b - 1) == 0
    size = 1 << (m * b).bit_length()
    l, h = [np.fft.rfft(mass(m, q + s), size) for s in (-e, e)]
    f = (l + h) / 2
    t, d = (1 + r) * f, r * l * h
    for _ in range(b.bit_length() - 1):
        f, t, d = t * f - d, t * t - 2 * d, d * d
    raw = np.fft.irfft(f, size)
    neg = -raw[raw < 0].sum()
    z = np.maximum(raw[: m * b + 1], 0)
    return z / z.sum(), neg


for r in rng.uniform(-1, 1, 10):
    exact = np.zeros(17)
    for mask in range(16):
        f = np.array([0.5])
        for j in range(4):
            s = (mask >> j) & 1
            if j:
                f *= (1 + (r if s == last else -r)) / 2
            f = np.convolve(f, mass(4, q + (e if s else -e)))
            last = s
        exact += f
    np.testing.assert_allclose(exact, law(4, 4, r)[0], rtol=0, atol=1e-14)

m, b = 64, 4096
n = m * b
j = np.arange(1, b)
print("r ratio risk_at_159206 k neg")
for r in [-1, 0, 0.5, 0.8, 0.9, 0.99, 1]:
    f, neg = law(m, b, r)
    c = f.cumsum()
    k = np.searchsorted(c, beta, side="right") - 1
    v = 1 + e**2 / (q * (1 - q)) * (m - 1 + 2 * m / b * ((b - j) @ (r**j)))
    print(f"{r} {v:.7f} {c[159206]:.9f} {k} {neg:.2e}")
    assert c[k] + 1e-8 < beta < c[k + 1] - 1e-8
    assert neg < 1e-8
    assert abs(((np.arange(n + 1) - n * q) ** 2 @ f) / (n * q * (1 - q)) - v) < 0.001
    if r == 0:
        assert k == 159206
    if r == 1:
        assert k == 158992
        assert abs(f - (mass(n, q - e) + mass(n, q + e)) / 2).sum() < 1e-7
    if r == 0.8:
        assert k == 159205 and c[159206] > beta
