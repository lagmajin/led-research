"""Consecutive stationary flash trains."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(203)
r = np.array([0.9985, 0.9995])
T = np.zeros((len(r), 2, 2))
T[:, 0, 0] = 1
T[:, 1, 1] = r
Z = np.array([[0.0, 1.0], [1.0, t]])
W = q * (1 - q) / eps**2 * np.eye(2) + (2 * q - 1) / eps * Z


def mul(A):
    C = np.zeros_like(A)
    for i, j in np.ndindex(4, 4):
        C[i:, j:] += A[i, j] @ A[: 4 - i, : 4 - j]
    return C


base = np.zeros((4, 4, 2, 2))
base[0, 0] = np.eye(2)
base[1, 0] = base[0, 1] = Z
base[1, 1] = W
for _ in range(6):
    base = mul(base)
A = base[:, :, None] @ T

print("n independent contiguous variance_factor_low high gain RMSE")
for j in range(13):
    n = 2**j
    b = 4096 // n
    c = comb(64 * n, 3)
    M = A[3, 0] / c
    mean = M[:, 0, 0]
    a = mean / t
    assert np.all(A >= 0)
    A33 = A[3, 3, :, 0, 0].copy()
    second = A33 / c**2
    for h in range(1, b) if j >= 8 else ():
        cross = mean**2 + M[:, 0, 1] * M[:, 1, 0] * r ** (n * (h - 1))
        second += 2 * (b - h) * cross / b
    second /= b
    if j < 12:
        A = mul(A)
    if j < 8:
        continue
    L, H = 0.6 / a[0], 1.4 / a[1]
    if L > H:
        assert n == 4096
        print(n, "infeasible")
        continue

    v = second - t * t * a * a

    independent = {256: 439, 512: 193, 1024: 130, 2048: 1351}[n]
    # Projecting the train mean onto the off-diagonal transition modes.
    g = (1 - r**4096) / (b * (1 - r**n))
    C = M[:, 0, 1] * M[:, 1, 0] * g**2
    rho = r**4096

    def var(K):
        z = (K * (1 - rho) - 1 + rho**K) / (1 - rho) ** 2
        return v / K + 2 * C * z / K**2

    for K in [1, 2, 8, 64, 4096]:
        count = b * K
        # All b*K blocks treated as a single sequence, finite-sum reference.
        h = np.arange(1, count)[:, None]
        off = M[:, 0, 1] * M[:, 1, 0] * r ** (n * (h - 1))
        ref = (A33 / c**2 - mean**2) / count + 2 * ((count - h) * off).sum(0) / count**2
        assert np.allclose(var(K), ref, rtol=1e-11, atol=1e-12)

    def optimum(K):
        V = var(K)
        Q = V + t * t * a * a
        cross = 2 * t * t * (a[1] - a[0]) / (Q[1] - Q[0])
        cand = np.clip(np.r_[L, H, t * t * a / Q, cross], L, H)

        def risk(x):
            return np.max(V * x**2 + t * t * (a * x - 1) ** 2, axis=-1)

        best = cand[np.argmin(risk(cand[:, None]))]
        return best, np.sqrt(risk(best))

    first = next(k for k in range(1, 4097) if optimum(k)[0] > L + 1e-12)
    best, rmse = optimum(4096)
    factor = var(4096) * 4096 / v
    assert first == {256: 440, 512: 194, 1024: 131, 2048: 1773}[n]
    sample = rng.uniform(L, H, (1000, 1))
    assert (
        rmse**2
        <= np.max(var(4096) * sample**2 + t * t * (a * sample - 1) ** 2, axis=1).min()
        + 1e-10
    )
    assert np.all(factor > 1)
    assert abs(best - L) > 1e-8
    print(
        n,
        independent,
        first,
        *(f"{f:.6f}" for f in factor),
        f"{best:.6f}",
        f"{rmse:.6f}",
    )
