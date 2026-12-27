"""Minimax relative bias for pooled xenon triplets with uncertain persistence."""

from math import comb
import numpy as np


def coefficients(n):
    h = np.arange(1, n)
    c = (n - h) * (2 * comb(64, 2) * 64 + (h - 1) * 64**3)
    c = np.r_[n * comb(64, 3), c]
    assert c.sum() == comb(64 * n, 3)
    return c / c.sum()


def bounds(n):
    weights = coefficients(n)
    a = lambda r: weights @ (r ** np.arange(n))
    lo, center, hi = map(a, [0.9985, 0.999, 0.9995])
    mid = (lo + hi) / 2
    nominal = max(hi / center - 1, 1 - lo / center)
    robust = (hi - lo) / (hi + lo)
    assert nominal + 1e-14 >= robust
    return lo, hi, center, mid, nominal, robust


rng = np.random.default_rng(199)
print("n lo hi nominal_scale robust_scale nominal_bias robust_bias")
for n in (1, 64, 128, 256, 512, 1024, 2048, 4096):
    row = bounds(n)
    print(n, *(f"{x:.6f}" for x in row))
    lo, hi, center, mid, nominal, robust = row
    grid = np.linspace(0.9985, 0.9995, 101)
    values = np.polynomial.polynomial.polyval(grid, coefficients(n))
    assert np.isclose(abs(values / mid - 1).max(), robust, atol=1e-12, rtol=0)
    alternatives = rng.uniform(0.1, 1, size=1000)
    errors = abs(values[:, None] / alternatives - 1).max(axis=0)
    assert errors.min() >= robust - 1e-12
    assert (robust <= 0.1) == (n <= 256)
    if n == 2048:
        assert abs(center - 0.398087) < 1e-6
