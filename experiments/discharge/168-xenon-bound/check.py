"""Bound schedule errors before collecting any reference observations."""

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
truth = np.r_[np.full(803, 0.99), 0.60, np.full(803, 0.21)]
estimate = np.minimum(0.95, truth)
rng = np.random.default_rng(168)


def assess(label, upper, actual):
    end = 0
    holds = []
    for _ in range(N):
        product, z = 1.0, 1.0
        while product > eps:
            j = end % len(upper)
            product *= upper[j]
            z *= actual[j]
            end += 1
        holds.append(z)
    bad = pass_rate(0.15, holds)
    ok = (good * pass_rate(0.05, holds)) ** 6
    print(label, 516 + 4 * end, max(holds), bad, ok)
    return bad, ok, max(holds), 516 + 4 * end


print("label flashes max_product reference_pass good_accept")
oracle = assess("oracle", truth, truth)
assert oracle[2] <= eps
for cap in [0.98, 0.97, 0.95]:
    raw = assess(str(cap), np.minimum(cap, truth), truth)
assert raw[0] > 0.05 and raw[1] < 0.80
upper = np.minimum(1.0, estimate + 0.04)
assert np.all(upper >= truth)
safe = assess("margin", upper, truth)
assert safe[0] <= risk and safe[1] >= power and safe[2] <= eps
test = assess("random", upper, upper * rng.random(len(upper)))
assert test[2] <= eps
print("extra vs naive, oracle", safe[3] - raw[3], safe[3] - oracle[3])
print("joint failure budget", (0.05 - risk) / (1 - risk), 1 - 0.8 / power)
delta = 0.00083
assert risk * (1 - delta) + delta < 0.05 and power * (1 - delta) > 0.80
assert power * (1 - 0.001) < 0.80
