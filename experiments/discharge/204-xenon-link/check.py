"""Stationary flash trains with gaps."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(204)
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

print("n gap previous worst finite_4096 budget_K budget_ratio")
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

    def limit(gap):
        return 1 + 2 * C * r**gap / (v * (1 - r ** (4096 + gap)))

    def variance(gap, K):
        rho = r ** (4096 + gap)
        z = (K * (1 - rho) - 1 + rho**K) / (1 - rho) ** 2
        return v / K + 2 * C * r**gap * z / K**2

    gap = max(
        0,
        int(
            np.ceil(np.max(np.log(0.01 * v / (2 * C + 0.01 * v * r**4096)) / np.log(r)))
        ),
    )
    assert limit(gap).max() <= 1.01 < limit(gap - 1).max()
    for G in [0, gap, *rng.integers(1, 8000, 5)]:
        K = 32
        idx = np.arange(K * b)
        start = idx * n + idx // b * G
        i, jj = np.triu_indices(len(idx), 1)
        dist = start[jj] - start[i] - n
        cov = M[:, 0, 1] * M[:, 1, 0] * (r ** dist[:, None]).sum(0)
        ref = (A33 / c**2 - mean**2) / len(idx) + 2 * cov / len(idx) ** 2
        assert np.allclose(ref, variance(G, K), rtol=1e-11, atol=1e-12)
    K = (4096**2 + gap) // (4096 + gap)
    ratio = variance(gap, K) / variance(0, 4096)
    finite = variance(gap, 4096) * 4096 / v
    assert np.all(finite <= limit(gap))
    assert np.all(ratio > 1)
    print(
        n,
        gap,
        f"{limit(gap - 1).max():.9f}",
        f"{limit(gap).max():.9f}",
        f"{finite.max():.9f}",
        K,
        f"{ratio.max():.6f}",
    )
