"""Block-length normalization and global calibration. Polynomial moments from experiments 207-208."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(211)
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


def envelope(limit, d):
    ix = slice(limit + 1)
    return (
        (m[:, ix] - d * abs(slope[:, ix])).min((1, 2)),
        (m[:, ix] + d * abs(slope[:, ix])).max((1, 2)),
    )


def tol(lo, hi, k):
    weights = np.array([1.0, k])
    L, U = np.min(weights * lo), np.max(weights * hi)
    s = 2 * t / (L + U)
    e = (U - L) / (U + L)
    np.testing.assert_allclose([1 - L * s / t, U * s / t - 1], [e, e])
    return 100 * e, s


print("Gmax h k_lo k_hi err_pct(k=1,2,3,4) s3")
for gmax, d in [(0, 0), (16, 0.5), (64, 0.5), (64, 1)]:
    lo, hi = envelope(gmax, d)
    k_lo = 0.6 * hi[0] / (1.4 * lo[1])
    k_hi = 1.4 * lo[0] / (0.6 * hi[1])
    errs = [tol(lo, hi, k)[0] for k in (1, 2, 3, 4)]
    print(gmax, 0.01 * d, *[f"{x:.9f}" for x in (k_lo, k_hi, *errs, tol(lo, hi, 3)[1])])
    assert 2 < k_lo < 3 < k_hi < 4
    assert errs[2] < min(errs[:2] + errs[3:])
    np.testing.assert_allclose(errs[2], 100 * max((hi - lo) / (hi + lo)))
    assert (errs[2] <= 40) == (gmax <= 16)
e = np.array([tol(*envelope(g, 0.5), 3)[0] for g in G])
assert np.all(np.diff(e) >= -1e-12)
g = G[e <= 40][-1]
print("max_G err_pct_G err_pct_next", g, f"{e[g]:.9f}", f"{e[g + 1]:.9f}")
assert g == 17 and e[17] < 40 < e[18]
