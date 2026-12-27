"""Stop at a local product budget, independent of the detection outcomes."""

import numpy as np


def distribution(n, r, holds=None):
    a = np.zeros((2, n + 1))
    a[0, 0], a[1, 1] = 1 - r, r
    if holds is None:
        holds = np.zeros(n - 1)
    assert len(holds) == n - 1
    for z in holds:
        b = a.sum(axis=0) * (1 - z)
        a *= z
        a[0] += (1 - r) * b
        a[1, 1:] = a[1, :-1] + r * b[:-1]
        a[1, 0] = 0
    assert abs(a.sum() - 1) < 1e-12
    return a.sum(axis=0)


x, y = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
x[::5], y[::4] = distribution(421, 0.05), distribution(91, 0.0425)
good = distribution(64, 0.10)[:13].sum() * np.convolve(x, y)[:170].sum()
N = 157


def pass_rate(r, z):
    return distribution(N + 1, r, z)[:17].sum()


def bounds(r, eps):
    f0 = pass_rate(r, np.zeros(N))
    f1 = pass_rate(r, np.eye(1, N)[0])
    slope = f1 - f0
    # Total weight of configurations with two or more retained edges.
    tail = N * (N - 1) / 2 * eps**2
    print("r f0 f1 tail", r, f0, f1, tail)
    return f0 + min(0, slope) * N * eps - tail, f0 + max(0, slope) * N * eps + tail


eps = 0.00005
risk = bounds(0.15, eps)[1]
power = (good * bounds(0.05, eps)[0]) ** 6
assert risk < 0.05 and power > 0.80
print("risk upper, power lower", risk, power)
p = np.r_[np.full(803, 0.21), 0.60, np.full(803, 0.99)]
uniform = int(np.ceil(np.log(eps) / np.log(p.max())))
assert p.max() ** uniform <= eps < p.max() ** (uniform - 1)
cost = 516 + 4 * N * uniform
print("uniform gap, flashes", uniform, cost)
rng = np.random.default_rng(167)
for name, profile in [
    ("burst", p),
    ("reverse", p[::-1]),
    ("shuffle", rng.permutation(p)),
]:
    z, end = [], 0
    for _ in range(N):
        prod = 1.0
        while prod > eps:
            prod *= profile[end % len(p)]
            end += 1
        z.append(prod)
    flashes = 516 + 4 * end
    measured = pass_rate(0.15, z)
    accept = (good * pass_rate(0.05, z)) ** 6
    assert measured <= risk and accept >= power and flashes < cost
    print(
        name, end, flashes, cost - flashes, 100 * (1 - flashes / cost), measured, accept
    )
gaps = 11 - np.diff(np.arange(158) * 120 // 157)
old = np.multiply.reduceat(p, np.r_[0, gaps.cumsum()[:-1]])
print("old passage at r=.15", pass_rate(0.15, old), 516 + 4 * len(p))
assert pass_rate(0.15, old) > 0.05
