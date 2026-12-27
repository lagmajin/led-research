"""Nonstationary flash-train variance."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(207)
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

N = 4096


def lift(P, M, S):
    O = np.zeros_like(P)
    return np.block([[P, M, S], [O, P, 2*M], [O, O, P]])


def moments(H, k):
    R = np.linalg.matrix_power(H, k)
    m = R[..., 0, 2] / k
    return m, R[..., 0, 4] / k**2 - m*m


print("n G K worst_low worst_high max_min_ratio selected_gap")
for j in range(1, 12):
    A = mul(A)
    if j < 9:
        continue
    n = 2**j
    c = comb(64*n, 3)
    B = lift(A[0, 0], A[3, 0]/c, A[3, 3]/float(c)**2)
    R = np.linalg.matrix_power(B, N//n)
    ref = moments(R, N)[1]
    scores = []
    for G in range(65):
        k = (N*N+G)//(N+G)
        u = .95**G
        delta = np.array([-.01, 0, .01, rng.uniform(-.01, .01)])
        P = np.tile(np.eye(2), (4, 1, 1, 1))
        P[..., 1, 1] = u
        P[:, 0, 0, 1] = (1-u)*delta*10/3
        H = R @ np.kron(np.eye(3), P)
        mean, v = moments(H, k)
        a = (v[0]+v[2])/2-v[1]
        b = (v[2]-v[0])/2
        x = delta[3]/.01
        np.testing.assert_allclose(v[3], v[1]+x*(b+x*a), rtol=1e-10)
        if G in (0, 16, 21):
            row = np.zeros(H.shape[:-1])
            row[..., 0] = 1
            for _ in range(k):
                row = np.einsum('...i,...ij->...j', row, H)
            np.testing.assert_allclose(row[..., 4]/k**2-mean**2, v, rtol=1e-8)
        z = np.clip(-b/(2*np.where(a == 0, 1, a)), -1, 1)
        worst = np.maximum(v[[0, 2]].max(0), v[1]+z*(b+z*a))
        feasible = .6*mean.max() <= 1.4*mean.min()
        scores.append(worst/ref if feasible else [np.inf]*2)
    best = np.max(scores, axis=1).argmin()
    gap = {512:3, 1024:16, 2048:21}[n]
    print(n, gap, (N*N+gap)//(N+gap), *['%.9f'%y for y in scores[gap]], '%.9f'%max(scores[best]), best)
    assert np.isfinite(scores[gap][0]) == (n != 2048)
    assert best == 0 and max(scores[gap]) > 1
