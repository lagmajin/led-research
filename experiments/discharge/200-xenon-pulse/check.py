"""Bounded-bias minimax MSE on a finite grid of synthetic persistence rates."""

from math import comb
import numpy as np

p, q, eps = 0.1, 0.610539221, 0.001
pi = np.array([p, 1 - p])
z = np.array([-3.0, 1 / 3])
t = pi @ z**3
v = q + eps * z
w = z**2 + v * (1 - v) / eps**2
r = np.linspace(0.9985, 0.9995, 101)
T = r[:, None, None] * np.eye(2) + (1 - r[:, None, None]) * pi


def mul(A):
    C = np.zeros_like(A)
    for i, j in np.ndindex(4, 4):
        C[i:, j:] += A[i, j] @ A[: 4 - i, : 4 - j]
    return C


base = np.zeros((4, 4, 2, 2))
base[0, 0] = np.eye(2)
base[1, 0] = base[0, 1] = np.diag(z)
base[1, 1] = np.diag(w)
for _ in range(6):
    base = mul(base)
A = base[:, :, None] @ T
rng = np.random.default_rng(200)
print("n nominal_RMSE minimax_bias_RMSE allowed_gain constrained_RMSE peak_bias")
for j in range(13):
    n = 2**j
    b = 4096 // n
    c = comb(64 * n, 3)
    M = A[3, 0] / c
    mean = (pi @ M).sum(-1)
    a = mean / t
    assert np.all(np.diff(a) >= -1e-12)
    var = (pi @ A[3, 3]).sum(-1) / c**2 - mean**2
    cov = ((pi @ M)[:, None, :] @ M).sum((1, 2)) - mean**2
    h = np.arange(1, b)
    V = var / b + 2 * cov * (r[:, None] ** (n * (h - 1)) @ (b - h)) / b**2
    if j < 12:
        A = mul(A)
    if j < 8:
        continue
    if n == 2048:
        assert np.isclose(np.sqrt(V[50]) / a[50], 20.801091, rtol=1e-6)

    def risk(g):
        return np.sqrt(np.max(V * g * g + t * t * (a * g - 1) ** 2))

    nom = 1 / a[50]
    mid = 2 / (a.min() + a.max())
    lo, hi = 0.6 / a.min(), 1.4 / a.max()
    if lo > hi:
        print(n, f"{risk(nom):.4f} {risk(mid):.4f} infeasible")
        assert n == 4096
        continue
    assert np.all((V + t * t * a * a) * lo > t * t * a)
    assert all(risk(lo) <= risk(x) for x in rng.uniform(lo, hi, 100))
    bias = abs(a * lo - 1).max()
    assert np.isclose(bias, 0.4)
    print(n, f"{risk(nom):.4f} {risk(mid):.4f} {lo:.6f} {risk(lo):.4f} {bias:.4f}")
