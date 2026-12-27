"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(184)
n, budget = 262144, 2750000
alpha = 0.000415
delta = alpha / 10
time = (np.arange(16) + 0.5) / 16
z = np.exp(-2j * np.pi * np.arange(n // 2 + 1) / (n + 2))


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def dist(prob):
    prod = np.ones_like(z)
    rates, sizes = np.unique(prob, return_counts=True)
    for u, count in zip(rates, sizes):
        prod *= (1 + u * (z - 1)) ** (count * (n // 16))
    mass = np.fft.irfft(prod, n + 2)
    assert abs(mass.sum() - 1) < 1e-10 and abs(mass[mass < 0].sum()) < 1e-8
    return np.cumsum(mass)


def binom(u):
    k = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log((n + 1 - k) / k) + np.log(u / (1 - u)))]
    pmf = np.exp(logs - logs.max())
    return np.cumsum(pmf / pmf.sum())


flat = binom(q(0.60, 0.5))
assert np.max(abs(flat - dist(np.full(16, q(0.60, 0.5)))[: n + 1])) < 1e-8

r = np.sqrt(-np.log(delta) / (2 * budget))


def cutoff(distance):
    tail = dist(q(0.64, 0.5 - r - 0.002 * distance))
    k = np.flatnonzero(tail >= alpha - delta - 1e-8)[0] - 1
    assert tail[k] + 1e-8 < alpha - delta < tail[k + 1]
    return k, tail[k] + delta + 1e-8


print("width gap_after mean_distance cutoff bound flat ramp")
for width in [0, 0.25, 0.5, 1]:
    distances = []
    for split in range(17):
        dt = time - split / 16 + np.where(np.arange(16) < split, -1, 1) * width / 2
        d = abs(dt)
        distances.append(np.sort(d))
        if split in (0, 4, 8):
            k, bound = cutoff(d)
            p = q(0.60, 0.5 + 0.002 * dt)
            ramp = dist(p)[k]
            print(
                width,
                split,
                d.mean(),
                k,
                f"{bound:.8f}",
                f"{flat[k]:.7f}",
                f"{ramp:.7f}",
            )
    assert np.all(np.array(distances) >= distances[8])
    assert k == 161595 if width == 0 else k < 161595
sim = sum(rng.binomial(n // 16, u, 100000) for u in p)
print("MC", (sim <= k).mean())
assert abs((sim <= k).mean() - ramp) < 0.005
