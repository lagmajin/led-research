"""Exact first two moments of pooled xenon triple products."""

from math import comb

import numpy as np

p, q, eps, r = 0.1, 0.610539221, 0.001, 0.999
pi = np.array([p, 1 - p])
T = r * np.eye(2) + (1 - r) * pi
z = np.array([-3.0, 1 / 3])
t = pi @ z**3
v = q + eps * z
w = z**2 + v * (1 - v) / eps**2


def multiply(A, B):
    # Bivariate matrix polynomial modulo u^4 and v^4.
    C = np.zeros_like(A)
    for i, j in np.ndindex(4, 4):
        C[i:, j:] += A[i, j] @ B[: 4 - i, : 4 - j]
    return C


def attenuation(n):
    # All triples of distinct detections; repeated group indices allowed.
    h = np.arange(1, n)
    count = (n - h) * (2 * comb(64, 2) * 64 + (h - 1) * 64**3)
    assert n * comb(64, 3) + count.sum() == comb(64 * n, 3)
    return (n * comb(64, 3) + count @ (r**h)) / comb(64 * n, 3)


A = np.zeros((4, 4, 2, 2))
A[0, 0] = np.eye(2)
A[0, 1] = A[1, 0] = np.diag(z)
A[1, 1] = np.diag(w)
for _ in range(6):
    A = multiply(A, A)
A = A @ T
print("groups blocks attenuation raw_mean corrected_SD doublings")
for j in range(13):
    n = 2**j
    b = 4096 // n
    count = comb(64 * n, 3)
    a = attenuation(n)
    M = A[3, 0] / count
    mean = (pi @ M).sum()
    assert abs(mean - a * t) < 1e-9
    var = (pi @ A[3, 3]).sum() / count**2 - mean**2
    cov = (pi @ M @ M).sum() - mean**2
    h = np.arange(1, b)
    avg = var / b + 2 * cov * ((b - h) @ (r ** (n * (h - 1)))) / b**2
    sd = np.sqrt(avg) / a
    if j in (0, 4, 8, 9, 10, 11, 12):
        print(f"{n} {b} {a:.6f} {mean:.6f} {sd:.6f} {j}")
    if j == 0:
        assert abs(sd - 8879.206901) < 1e-5
    if j == 12:
        assert a < 0.25 and sd > 1
    else:
        A = multiply(A, A)
rng = np.random.default_rng(198)
for _ in range(16):
    i, j, k = sorted(rng.integers(0, 4096, 3))
    exact = (
        (pi * z)
        @ np.linalg.matrix_power(T, j - i)
        @ np.diag(z)
        @ np.linalg.matrix_power(T, k - j)
        @ z
    )
    assert abs(exact - t * r ** (k - i)) < 1e-10
