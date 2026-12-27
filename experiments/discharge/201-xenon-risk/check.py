"""Secant bounds for continuous persistence rates."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(201)
r = np.r_[0.99849, 0.9985, 0.9995, 0.99951, rng.uniform(0.9985, 0.9995, 16)]
T = np.zeros((len(r), 2, 2))
T[:, 0, 0] = 1
T[:, 1, 1] = r
Z = np.array([[0.0, 1.0], [1.0, t]])
W = q * (1 - q) / eps**2 * np.eye(2) + (2 * q - 1) / eps * Z
reference = {256: 27.8019, 512: 19.1642, 1024: 17.3455, 2048: 22.5122}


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

print("n gain gain_slope_half rate_slope_bound max_RMSE")
for j in range(13):
    n = 2**j
    b = 4096 // n
    c = comb(64 * n, 3)
    M = A[3, 0] / c
    mean = M[:, 0, 0]
    a = mean / t
    assert np.all(A >= 0)
    second = A[3, 3, :, 0, 0] / c**2
    for h in range(1, b) if j >= 8 else ():
        cross = mean**2 + M[:, 0, 1] * M[:, 1, 0] * r ** (n * (h - 1))
        second += 2 * (b - h) * cross / b
    second /= b
    if j < 12:
        A = mul(A)
    if j < 8:
        continue
    L, H = 0.6 / a[1], 1.4 / a[2]
    if L > H:
        assert n == 4096
        print(n, "infeasible")
        continue
    left = (second[1] - second[0]) / (r[1] - r[0])
    right = (a[3] - a[2]) / (r[3] - r[2])
    gain_slope = L * second[1] - t * t * a[2]
    rate_slope = L * (L * left - 2 * t * t * right)
    risk = L**2 * second - 2 * t * t * L * a + t * t
    assert gain_slope > 0 and rate_slope > 0
    assert np.all(risk[4:] <= risk[2]) and np.all(np.abs(L * a[4:] - 1) <= 0.4)
    assert np.isclose(risk[2] ** 0.5, reference[n], atol=5e-5, rtol=0)
    print(n, f"{L:.6f} {gain_slope:.3f} {rate_slope:.3f} {risk[2] ** 0.5:.4f}")
