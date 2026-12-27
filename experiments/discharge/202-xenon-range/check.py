"""Independent flash trains, endpoint minimax."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(202)
r = np.array([0.9985, 0.9995])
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

print("n switch Kfirst gain_4096 old_RMSE new_RMSE")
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
    L, H = 0.6 / a[0], 1.4 / a[1]
    if L > H:
        assert n == 4096
        print(n, "infeasible")
        continue

    v = second - t * t * a * a
    bias = t * t * (L * a - 1) ** 2
    assert v[1] > v[0] and bias[0] > bias[1]
    switch = L * L * (v[1] - v[0]) / (bias[0] - bias[1])
    critical = L * v / (t * t * a * (1 - L * a))

    def slope(K):
        worst = np.argmax(L * L * v / K + bias)
        return L * v[worst] / K + t * t * a[worst] * (L * a[worst] - 1)

    assert not switch.is_integer()
    assert critical[1] > switch or L * a[1] >= 1
    first = int(np.floor(max(switch, critical[0]))) + 1
    assert slope(first - 1) > 0 > slope(first)
    assert first == {256: 439, 512: 193, 1024: 130, 2048: 1351}[n]
    for K in [1, first - 1, first, 4096]:
        Q = v / K + t * t * a * a

        def risk(g):
            return np.max(v / K * g**2 + t * t * (a * g - 1) ** 2, axis=-1)

        cross = 2 * t * t * (a[1] - a[0]) / (Q[1] - Q[0])
        candidates = np.clip(np.r_[L, H, t * t * a / Q, cross], L, H)
        best = candidates[np.argmin(risk(candidates[:, None]))]
        assert (best == L) == (K < first)
        assert risk(best) <= risk(rng.uniform(L, H, (1000, 1))).min() + 1e-12
        if K == 1:
            assert abs(np.sqrt(risk(best)) - reference[n]) < 5e-5
    print(
        n,
        f"{switch:.4f}",
        first,
        f"{best:.6f} {np.sqrt(risk(L)):.5f} {np.sqrt(risk(best)):.5f}",
    )
