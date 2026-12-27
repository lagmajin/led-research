"""Identify xenon low-state prevalence using distinct detections only."""

import numpy as np
from itertools import combinations
from math import comb

rng = np.random.default_rng(197)
q, eps = 0.610539221, 0.001


def triples(k, m):
    sums = [k * (1 - q) ** i + (m - k) * (-q) ** i for i in [1, 2, 3]]
    a, b, c = sums
    return (a**3 - 3 * a * b + 2 * c) / (6 * comb(m, 3))


def invert(t):
    return 0.5 * (1 + t / np.hypot(t, 2))


for _ in range(20):
    x = rng.binomial(1, q, size=12)
    ref = np.mean([a * b * c for a, b, c in combinations(x - q, 3)])
    assert abs(ref - triples(x.sum(), len(x))) < 1e-15

m = 64
print("triples", comb(m, 3))
print("p t inverse naive_cubic SD independent_groups")
for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
    v = q + eps * np.array([-np.sqrt((1 - p) / p), np.sqrt(p / (1 - p))])
    k = np.arange(m + 1)
    mass = np.array([comb(m, i) for i in range(m + 1)], float) * (
        np.array([p, 1 - p]) @ (v[:, None] ** k * (1 - v[:, None]) ** (m - k))
    )
    assert abs(mass.sum() - 1) < 1e-13
    u = triples(k, m) / eps**3
    t = (2 * p - 1) / np.sqrt(p * (1 - p))
    estimate = mass @ u
    assert abs(estimate - t) < 1e-7 and abs(invert(estimate) - p) < 1e-7
    naive = mass @ ((k / m - q) / eps) ** 3
    var = mass @ (u - t) ** 2
    print(
        f"{p:.2f} {t:.6f} {invert(estimate):.6f} {naive:.3f} {np.sqrt(var):.2f} {int(np.ceil(var))}"
    )
    assert invert(naive) < 0.001 and var > 4096
    # The conditional mean is (v_i-q)^3 / eps^3. Centered functions
    # of a two-state chain have correlation r^h.
    if p == 0.1:
        b, r = 4096, 0.999
        h = np.arange(1, b)
        latent = np.array([p, 1 - p]) @ (((v - q) / eps) ** 3 - t) ** 2
        avg = var / b + 2 * latent * np.sum((b - h) * r**h) / b**2
        assert avg > var / b
        print(
            f"SD4096 independent {np.sqrt(var / b):.6f} correlated {np.sqrt(avg):.6f}"
        )
