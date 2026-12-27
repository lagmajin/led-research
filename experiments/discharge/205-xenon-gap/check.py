"""Quicker decorrelation in a flash-train gap."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(205)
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

print("n max_gap s16 best_gap_at_095 ratio_low ratio_high tested")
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

    # Projecting the train mean onto the off-diagonal transition modes.
    g = (1 - r**4096) / (b * (1 - r**n))
    C = M[:, 0, 1] * M[:, 1, 0] * g**2

    budget = 4096**2

    def variance(G, s):
        K = (budget + G) // (4096 + G)
        u = np.asarray(s) ** G
        rho = r**4096 * u
        z = (K * (1 - rho) - 1 + rho**K) / (1 - rho) ** 2
        return v / K + 2 * C * u * z / K**2

    ref = variance(0, 1.0)
    minimum = int(np.floor(np.max(v / ref))) + 1
    last = (budget - 4096 * minimum) // (minimum - 1)
    assert np.all(variance(last, 0.0) < ref)
    assert np.any(variance(last + 1, 0.0) >= ref)
    for G in [1, 16, *rng.integers(1, 100, 4)]:
        K = (budget + G) // (4096 + G)
        h = np.arange(1, K)[:, None]
        rate = rng.uniform(0.8, 1.0)
        direct = (
            v / K
            + 2 * C * rate**G * ((K - h) * (rate**G * r**4096) ** (h - 1)).sum(0) / K**2
        )
        assert np.allclose(direct, variance(G, rate), rtol=1e-12, atol=0)
    lo, hi = 0.0, 1.0
    if last >= 16:
        for _ in range(45):
            mid = (lo + hi) / 2
            if np.all(variance(16, mid) < ref):
                lo = mid
            else:
                hi = mid
        assert np.all(variance(16, lo) < ref) and np.any(variance(16, hi) >= ref)
    g = np.arange(last + 1)[:, None]
    ratios = variance(g, 0.95) / ref
    best = np.max(ratios, axis=1).argmin()
    assert np.all(
        variance(last + 1, 0.95) >= v / ((budget + last + 1) // (4096 + last + 1))
    )
    print(
        n,
        last,
        f"{lo:.9f}" if last >= 16 else "none",
        best,
        *[f"{x:.8f}" for x in ratios[best]],
        len(g),
    )
    scan = np.arange(4097)[:, None]
    assert np.max(variance(scan, 0.95) / ref, axis=1).argmin() == best
    if n == 2048:
        assert best == 21 and np.all(ratios[best] < 1)
    if n == 256:
        assert best == 0 and last < 16
