"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(182)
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
print("center factors mean max constant_cutoff cutoff bound flat ramp")
values = {}
for k in [14, 16, 17, 18, 20]:
    mid = k / 32
    margin = r + 0.002 * abs(time - mid)
    rates = q(0.64, 0.5 - margin)
    tail = dist(rates)
    cutoff = np.searchsorted(tail, alpha - delta - 1e-8) - 1
    worst = binom(rates.min())
    uniform = np.searchsorted(worst, alpha - delta - 1e-8) - 1
    assert tail[cutoff] + 1e-8 < alpha - delta < tail[cutoff + 1]
    print(
        k,
        len(np.unique(rates)),
        f"{margin.mean():.10f}",
        f"{margin.max():.10f}",
        uniform,
        cutoff,
        f"{tail[cutoff] + delta + 1e-8:.8f}",
        f"{flat[cutoff]:.7f}",
        f"{ramp[cutoff]:.7f}",
    )
    values[k] = (uniform, cutoff, tail)
assert np.array_equal(values[16][2], values[18][2])
print("CDF difference", abs(values[17][2] - values[16][2]).max())
estimate = sum(rng.binomial(n // 16, p, 200000) for p in q(0.60, 0.5 + time * 0.002))
best = values[17][1]
assert abs((estimate <= best).mean() - ramp[best]) < 0.005
print("MC ramp", (estimate <= best).mean())
assert values[17][0] > values[16][0]
assert values[17][1] == values[16][1] == 161595
assert values[14][1] < values[17][1]
assert 1e-7 < abs(values[17][2] - values[16][2]).max() < 1e-6
