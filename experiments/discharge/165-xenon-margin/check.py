"""Uniform interpolation bounds for uncertain four-flash persistence."""

import numpy as np


def pmf(n, r, persistence=0.0):
    # Keep the state and cumulative count as the final two axes.
    rho = np.broadcast_to(persistence, (n - 1,) + np.shape(persistence)[1:])
    size = 17 if n == 158 else n + 1
    a = np.zeros(rho.shape[1:] + (2, size))
    a[..., 0, 0], a[..., 1, 1] = 1 - r, r
    for p in rho:
        refresh = (1 - p[..., None]) * a.sum(axis=-2)
        a *= p[..., None, None]
        a[..., 0, :] += (1 - r) * refresh
        a[..., 1, 1:] = a[..., 1, :-1] + r * refresh[..., :-1]
        a[..., 1, 0] = 0
    m = a.sum(axis=-2)
    if size == n + 1:
        assert np.max(abs(m.sum(axis=-1) - 1)) < 1e-12
    return m


def main_pass(p, q):
    a, b = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
    a[::5], b[::4] = pmf(421, p), pmf(91, q)
    return np.convolve(a, b)[:170].sum()


good = pmf(64, 0.1)[:13].sum() * main_pass(0.05, 0.0425)
ordinary = pmf(64, 0.286018)[:13].sum()
main = main_pass(0.1081754932 * 0.85, 0.1081754932 * (0.95 - 0.286018))
print("other bounds", ordinary, main)
assert max(ordinary, main) < 0.05


def evaluate(rho):
    risk = pmf(158, 0.15, rho)[..., :17].sum(axis=-1)
    power = (good * pmf(158, 0.05, rho)[..., :17].sum(axis=-1)) ** 6
    return risk, power


def bound(k, maximum, intervals=8192):
    x = np.linspace(0, maximum, intervals + 1)
    risk, power = evaluate(x[None, :] ** k[:, None])
    d1 = (k * maximum ** (k - 1)).sum()
    d2 = (k * (k - 1) * maximum ** (k - 2)).sum()
    error = (d2 + 2 * d1**2) * (maximum / intervals) ** 2 / 8
    return risk.max() + error, power.min() - 6 * error, error


rng = np.random.default_rng(165)
print("upper short long risk power interpolation flashes")
for maximum, long in [(0.51, 8), (0.55, 9), (0.60, 11)]:
    short = np.arange(158)
    gaps = long - np.diff(np.arange(158)[:, None] * short // 157, axis=0)
    r, t = evaluate(maximum**gaps)
    feasible = (r <= 0.05) & (t >= 0.8)
    j = short[feasible][-1]
    k = gaps[:, j]
    assert not feasible[j + 1 :].any() and j < 157
    risk, power, err = bound(k, maximum)
    print(maximum, j, 157 - j, risk, power, err, 516 + 4 * k.sum())
    print("next", r[j + 1], t[j + 1], "constant cost", 516 + 4 * 157 * long)
    assert risk <= 0.05 and power >= 0.8
    assert np.allclose(evaluate(maximum ** k[::-1]), [r[j], t[j]], atol=1e-13, rtol=0)
    samples = rng.uniform(0, maximum, 128)
    test = evaluate(samples[None, :] ** k[:, None])
    assert test[0].max() <= risk and test[1].min() >= power

    if maximum == 0.51:
        coarse = bound(k, maximum, 2048)
        print("coarse grid", *coarse)
        assert coarse[0] > 0.05
        old = 8 - np.diff(np.arange(158) * 63 // 157)
        print("old design", *evaluate(maximum**old))
        assert evaluate(maximum**old)[0] > 0.05
