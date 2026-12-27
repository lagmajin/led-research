"""Shared pause and scale. Polynomial moments from experiments 207-208."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(210)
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
    return np.block([[P, M, S], [O, P, 2 * M], [O, O, P]])


def moments(H, k):
    R = np.linalg.matrix_power(H, k)
    m = R[..., 0, 2] / k
    return m, R[..., 0, 4] / k**2 - m * m


G = np.arange(65)
K = (N * N + G) // (N + G)
stats = []
for j in range(1, 12):
    A = mul(A)
    if j < 10:
        continue
    n = 2**j
    c = comb(64 * n, 3)
    R = np.linalg.matrix_power(
        lift(A[0, 0], A[3, 0] / c, A[3, 3] / float(c) ** 2), N // n
    )
    ref = moments(R, N)[1]

    def exact(g, x):
        u = 0.95**g
        P = np.tile(np.eye(2), (len(x), 1, 1, 1))
        P[..., 1, 1] = u
        P[:, 0, 0, 1] = (1 - u) * x * 0.01 * 10 / 3
        m, v = moments(R @ np.kron(np.eye(3), P), K[g])
        return m, v / ref

    x = np.array([-1.0, 0.0, 1.0, rng.uniform(-1, 1)])
    m, v = map(np.array, zip(*(exact(g, x) for g in G)))
    slope = (m[:, 2] - m[:, 0]) / 2
    b = (v[:, 2] - v[:, 0]) / 2
    a = (v[:, 2] + v[:, 0]) / 2 - v[:, 1]
    np.testing.assert_allclose(v[:, 3], v[:, 1] + x[3] * (b + x[3] * a), rtol=1e-10)
    np.testing.assert_allclose(m[:, 3], m[:, 1] + x[3] * slope, rtol=1e-10)

    stats.append((m[:, 1], slope, v[:, 1], a, b))
m, slope, v, a, b = map(np.array, zip(*stats))


def gain(d, shared):
    y = np.clip(-b / (2 * np.where(a == 0, 1, a)), -d, d)
    worst = (v + np.maximum(d * (abs(b) + a * d), y * (b + y * a))).max(-1)
    lo = (m - d * abs(slope)).min(-1)
    hi = (m + d * abs(slope)).max(-1)
    possible = (lo > 0) & (1.4 * lo >= 0.6 * hi)
    result = np.where(possible, 100 * (1 - worst), -np.inf)
    if shared:
        bound = 1.4 * lo.min(0) >= 0.6 * hi.max(0)
        return np.where(bound, result.min(0), -np.inf)
    return result


print("h G K separate_gain_pct shared_pause_pct joint_tol_pct by_n_tol_pct")
for d in [0, 0.1, 0.2, 0.3, 0.5]:
    z = gain(d, False)
    joint = gain(d, True)
    both = z.min(0)
    g = both.argmax()
    lo = (m - d * abs(slope)).min(-1)
    hi = (m + d * abs(slope)).max(-1)
    L, U = lo.min(0), hi.max(0)
    assert np.all(L > 0)
    tol = (U - L) / (U + L)
    separate = (hi - lo) / (hi + lo)
    scale = 2 * t / (U + L)
    np.testing.assert_allclose(1 - L * scale / t, tol)
    np.testing.assert_allclose(U * scale / t - 1, tol)
    assert np.all(np.isneginf(joint)) and np.all(tol > 0.4)
    assert both[g] > 0 and np.all(separate[:, g] < 0.4)
    assert both[g] <= z.max(1).min() + 1e-12
    if d == 0:
        assert np.ptp(tol) < 1e-12
    print(
        f"{0.01 * d:.3f}",
        g,
        K[g],
        *(
            f"{e:.9f}"
            for e in [
                z.max(1).min(),
                both[g],
                100 * tol[g],
                *list(100 * separate[:, g]),
            ]
        ),
    )
    np.testing.assert_allclose(both[g], z.max(1).min(), atol=1e-10, rtol=0)
