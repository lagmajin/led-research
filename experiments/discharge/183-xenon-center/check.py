"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(183)
n, budget = 262144, 2750000
alpha = 0.000415
delta = alpha / 10
time = np.arange(1, 17) / 16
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
ramp = dist(q(0.60, 0.5 + time * 0.002))
r = np.sqrt(-np.log(delta) / (2 * budget))
x = abs(time - 17 / 32)


def cutoff(distance):
    tail = dist(q(0.64, 0.5 - r - 0.002 * distance))
    k = np.flatnonzero(tail >= alpha - delta - 1e-8)[0] - 1
    assert tail[k] + 1e-8 < alpha - delta < tail[k + 1]
    return k, tail


print("duration mean_distance naive_cutoff exact_cutoff bound flat ramp")
values = []
for width in [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 7 / 8]:
    y, inv = np.unique(x, return_inverse=True)
    if width:
        j = np.floor(budget * (0.5 - y / width) + 0.5).clip(0, budget)
        mean = (y + 2 * j / budget * (width / 2 - y - width * j / (2 * budget)))[inv]
    else:
        mean = x.copy()
    assert np.all((mean >= x) & (mean <= x + width / 4))
    k, tail = cutoff(mean)
    naive, _ = cutoff(x + width / 4)
    assert k >= naive
    values.append(k)
    print(
        width,
        mean.mean(),
        naive,
        k,
        f"{tail[k] + delta + 1e-8:.8f}",
        f"{flat[k]:.7f}",
        f"{ramp[k]:.7f}",
    )
pts = width * ((np.arange(budget) + 0.5) / budget - 0.5)
error = max(abs(abs(pts - v).mean() - u) for v, u in zip(x, mean))
print("distance max error", error, "terms", budget * 16, len(np.unique(x)))
assert error < 1e-13
assert values[0] == values[1] == 161595 and values[-1] < values[0]
sim = sum(rng.binomial(n // 16, p, 100000) for p in q(0.60, 0.5 + 0.002 * time))
print("MC ramp", (sim <= k).mean())
assert abs((sim <= k).mean() - ramp[k]) < 0.005
