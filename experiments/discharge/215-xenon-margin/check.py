"""First-moment propagation and gain drift margins for the synthetic xenon estimator."""

from math import comb

import numpy as np

rng = np.random.default_rng(213)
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
assert np.all((lo > 0) & (lo <= hi))


def error(s):
    return np.maximum(1 - s * lo / target, s * hi / target - 1) * 100


def margin(s):
    return np.minimum(1 - lower / s, upper / s - 1)


center = (lower + upper) / 2
assert np.all((center > 0) & (center < 1))
assert np.allclose(margin(center), (upper - lower) / (upper + lower), atol=1e-15, rtol=0)
print("G bits nominal_s robust_s nominal_ppm robust_ppm err_pct")
for bits in (12, 15, 16, 17, 18, 20):
    step = 2.0**-bits
    left = np.floor(center / step) * step
    best = np.where(margin(left) >= margin(left + step), left, left + step)
    a = np.floor(opt / step) * step
    nominal = np.where(error(a) <= error(a + step), a, a + step)
    assert np.all((np.minimum(a, left) > 0) & (np.maximum(a, left) + step < 1))
    assert np.all(margin(best) >= margin(nominal) - 1e-12)
    for g in (16, 17):
        print(
            g,
            bits,
            *(
                f"{v[g]:.10f}"
                for v in (
                    nominal,
                    best,
                    margin(nominal) * 1e6,
                    margin(best) * 1e6,
                    error(best),
                )
            ),
        )
        if bits <= 17:
            grid = np.arange(1, 2**bits) * step
            exact = np.minimum(1 - lower[g] / grid, upper[g] / grid - 1)
            assert best[g] == grid[exact.argmax()]
            nominal_error = np.maximum(1 - grid * lo[g] / target, grid * hi[g] / target - 1)
            assert nominal[g] == grid[nominal_error.argmin()]
    drift = margin(best)
    assert np.allclose(
        np.maximum(error(best * (1 + drift)), error(best * (1 - drift)))[drift >= 0],
        40,
        atol=1e-10,
        rtol=0,
    )
    test = drift + 1e-9
    assert np.all(
        np.maximum(error(best * (1 + test)), error(best * (1 - test)))[drift >= 0] > 40
    )
    if bits == 15:
        assert np.isclose(error(nominal)[17], 39.9982469837, rtol=0, atol=1e-9)
    if bits == 17:
        nominal17 = margin(nominal)[17]
        assert margin(best)[17] > 49e-6 > nominal17
    if bits == 20:
        assert margin(nominal)[17] < nominal17
print("G real_s max_ppm nominal_ppm")
for g in (16, 17, 18):
    print(
        g,
        f"{center[g]:.10f}",
        f"{margin(center)[g] * 1e6:.8f}",
        f"{margin(opt)[g] * 1e6:.8f}",
    )
assert margin(center)[18] < 0 < margin(center)[17] < 53e-6
assert margin(best)[17] > 52e-6 > margin(nominal)[17]
print("b17 exhaustive vs adjacent", 2**17 - 1, 2)
