"""Robust pause threshold. Moment matrices follow experiment 207."""

from math import comb
import numpy as np

q, eps = 0.610539221, 0.001
t = 8 / 3
rng = np.random.default_rng(208)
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
print("n best_at_zero old_limit last_G threshold lower_ratio upper_ratio mean_slack")
for j in range(1, 12):
    A = mul(A)
    if j < 9:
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

    def score(d):
        y = np.clip(-b / (2 * np.where(a == 0, 1, a)), -d, d)
        worst = (v[:, 1] + np.maximum(d * (abs(b) + a * d), y * (b + y * a))).max(1)
        hi = (m[:, 1] + d * abs(slope)).max(1)
        lo = (m[:, 1] - d * abs(slope)).min(1)
        slack = 1.4 * lo - 0.6 * hi
        return np.where(slack >= 0, worst, np.inf), slack

    old = score(0)[0].argmin()
    assert old > 0 and np.all(score(1)[0][1:] >= 1)
    left, right = np.zeros((65, 1)), np.ones((65, 1))
    for _ in range(42):
        mid = (left + right) / 2
        ok = score(mid)[0][:, None] < 1
        left, right = np.where(ok, mid, left), np.where(ok, right, mid)
    g = left[:, 0].argmax()
    d = left[g, 0]
    assert 0.001 < d < 0.999
    vals = []
    for z in [d - 1e-5, d + 1e-5]:
        s, sl = score(z)
        mm, vv = exact(g, np.array([-z, z]))
        np.testing.assert_allclose(s[g], vv.max(), rtol=1e-10)
        vals.append(s[g])
        if z > d:
            assert s[1:].min() >= 1
    assert vals[0] < 1 < vals[1] and sl[g] > 0
    print(
        n,
        old,
        "%.10f" % (left[old, 0] * 0.01),
        g,
        "%.10f" % (d * 0.01),
        *["%.12f" % r for r in vals],
        "%.8f" % sl[g],
    )
