"""First-moment propagation and robust quantization for the synthetic xenon estimator."""

from math import comb

import numpy as np

rng = np.random.default_rng(212)
target = 8 / 3
retention = np.array([0.9985, 0.9995])
T = np.zeros((2, 2, 2))
T[:, 0, 0] = 1
T[:, 1, 1] = retention
Z = np.array([[0.0, 1.0], [1.0, target]])
A = np.zeros((4, 2, 2, 2))
A[0] = np.eye(2)
A[1] = Z
N = 4096
G = np.arange(65)
K = (N**2 + G) // (N + G)
x = np.array([-1, 1, rng.uniform(-1, 1)])  # delta / 0.005
gap = np.tile(np.eye(2), (65, 3, 1, 1, 1))
gap[..., 1, 1] = 0.95 ** G[:, None, None]
gap[:, :, 0, 0, 1] = (1 - 0.95 ** G[:, None]) * x * 0.005 * 10 / 3
gap4 = np.kron(np.eye(2), gap)
means = []
for j in range(1, 18):
    C = np.zeros_like(A)
    for i in range(4):
        C[i:] += A[i] @ A[: 4 - i]
    A = C @ T if j == 6 else C
    if j < 16:
        continue
    P, M = A[0], A[3] / comb(2**j, 3)
    R = np.linalg.matrix_power(
        np.block([[P, M], [np.zeros_like(P), P]]), N * 64 // 2**j
    )
    m = np.array(
        [np.linalg.matrix_power(R @ g, int(k))[..., 0, 2] / k for g, k in zip(gap4, K)]
    )
    np.testing.assert_allclose(
        m[:, 2], ((1 - x[2]) * m[:, 0] + (1 + x[2]) * m[:, 1]) / 2, rtol=1e-11
    )
    means.append(m[:, :2] * (1 if j == 16 else 3))
values = np.stack(means)
lo = np.minimum.accumulate(values.min((0, 2, 3)))
hi = np.maximum.accumulate(values.max((0, 2, 3)))
opt = 2 * target / (lo + hi)
lower, upper = 0.6 * target / lo, 1.4 * target / hi


def error(s):
    return np.maximum(1 - s * lo / target, s * hi / target - 1) * 100


def fixed(bits):
    scale = 2**bits
    a = np.floor(opt * scale) / scale
    b = a + 1 / scale
    best = np.where(error(a) <= error(b), a, b)
    valid = np.ceil(lower * scale) <= np.floor(upper * scale)
    np.testing.assert_array_equal(valid, error(best) <= 40)
    assert np.all(np.diff(error(best)) >= -1e-10)
    return best


np.testing.assert_allclose(
    error(opt)[16:19], [39.958327816, 39.995607469, 40.030865275], atol=1e-8, rtol=0
)
print("G lower upper optimum fp16 fp16_pct min_bits")
B = np.arange(1, 25)
candidates = np.array([fixed(int(b)) for b in B])
f16 = opt.astype(np.float16).astype(float)
for g in [0, 15, 16, 17, 18]:
    ok = B[error(candidates)[:, g] <= 40]
    print(
        g,
        *[f"{v[g]:.10f}" for v in [lower, upper, opt, f16, error(f16)]],
        min(ok, default="-"),
    )
print("bits maxG s17 err17_pct nearest17_pct")
for bits in [8, 9, 10, 11, 12, 13, 14, 15, 16]:
    c = fixed(bits)
    nearest = np.rint(opt * 2**bits) / 2**bits
    print(
        bits,
        max(G[error(c) <= 40], default="-"),
        f"{c[17]:.10f}",
        f"{error(c)[17]:.10f}",
        f"{error(nearest)[17]:.10f}",
    )
assert np.all((opt > 0.25) & (opt < 0.5))
assert error(f16)[16] < 40 < error(f16)[17]
assert np.all(error(fixed(12))[17:] > 40)
assert min(B[error(candidates)[:, 16] <= 40]) == 9
assert min(B[error(candidates)[:, 17] <= 40]) == 15
assert lower[18] > upper[18]
assert error(fixed(15))[17] < 40 < error(np.rint(opt * 2**15) / 2**15)[17]
grid = np.arange(2**15) / 2**15
worst = np.maximum(1 - grid * lo[17] / target, grid * hi[17] / target - 1)
assert grid[worst.argmin()] == fixed(15)[17]
print("brute_force points compared two_neighbors", len(grid), 2)
