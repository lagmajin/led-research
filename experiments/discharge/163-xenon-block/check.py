"""Synthetic reference misses with persistence across four-flash blocks."""

import numpy as np


def mass(n, r, rho):
    # Joint count and current state, initialized at stationarity.
    a = np.zeros((2, n + 1))
    a[0, 0], a[1, 1] = 1 - r, r
    for _ in range(n - 1):
        m = a.sum(axis=0)
        a *= rho
        a[0] += (1 - rho) * (1 - r) * m
        a[1] += (1 - rho) * r * m
        a[1, 1:] = a[1, :-1].copy()
        a[1, 0] = 0
    assert abs(a.sum() - 1) < 1e-12
    return a.sum(axis=0)


def score(p, q):
    a, b = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
    a[::5] = mass(421, p, 0)
    b[::4] = mass(91, q, 0)
    return np.convolve(a, b)[:170].sum()


def pass_ref(r, rho):
    return mass(158, r, rho)[:17].sum()


good = mass(64, 0.1, 0)[:13].sum() * score(0.05, 0.0425)
bad_main = score(0.1081754932 * 0.85, 0.1081754932 * (0.95 - 0.286018))
bad_normal = mass(64, 0.286018, 0)[:13].sum()
assert max(bad_normal, bad_main) < 0.05
print("ordinary, main", bad_normal, bad_main)
print("stride persistence reference_risk good_power references flashes")
for k in range(1, 16):
    rho = 0.5**k
    risk = pass_ref(0.15, rho)
    power = (good * pass_ref(0.05, rho)) ** 6
    print(k, rho, risk, power, 421 + 158, 512 + 4 * (1 + 157 * k))
    if risk <= 0.05 and power >= 0.80:
        break
assert risk <= 0.05 and power >= 0.80
joint = min(
    pass_ref(0.18, 0.5), mass(64, 0.28, 0)[:13].sum(), score(0.109 * 0.82, 0.109 * 0.67)
)
print("joint", joint)
rng = np.random.default_rng(163)
n = 100000
s = rng.random(n) < 0.15
total = s.astype(int)
for _ in range(157):
    s = np.where(rng.random(n) < 0.5, s, rng.random(n) < 0.15)
    total += s
p = pass_ref(0.15, 0.5)
sd = np.sqrt(p * (1 - p) / n)
exact_var = 0.15 * 0.85 * (158 + 2 * sum((158 - i) * 0.5**i for i in range(1, 158)))
print(
    "MC, exact, SD, mean, target, variance, target",
    np.mean(total <= 16),
    p,
    sd,
    total.mean(),
    158 * 0.15,
    total.var(),
    exact_var,
)
assert abs(np.mean(total <= 16) - p) < 5 * sd
assert abs(total.mean() - 158 * 0.15) < 5 * np.sqrt(exact_var / n)
assert abs(total.var() / exact_var - 1) < 0.02

assert joint > 0.05 and k == 8
for n in (512,):
    risk = mass(n, 0.15, 0.5).cumsum()
    t = np.flatnonzero(risk < 0.05)[-1]
    power = (good * mass(n, 0.05, 0.5)[: t + 1].sum()) ** 6
    print(
        "dense n threshold risk power references flashes",
        n,
        t,
        risk[t],
        power,
        421 + n,
        512 + 4 * n,
    )
    assert power >= 0.80
