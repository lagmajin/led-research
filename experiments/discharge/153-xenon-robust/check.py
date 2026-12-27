"""Finite-sample certification for the adjacent sign condition in experiment 152."""

import numpy as np

t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
tau = np.array([0.1, 1.0])
p = np.array([0.45, 0.55])
e = np.exp(-np.maximum(t[:, None], 0) / tau)
m = np.c_[
    -np.diff(e, axis=0), np.diff(t), np.diff(t**2), np.diff(t**3), np.eye(6)[:, 1]
]
w = np.linalg.solve(m.T, [1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
noise = w @ w * 1e-8 / 3


def F(u):
    flash = -np.expm1(-np.maximum(u[..., None], 0) / tau) @ p
    return flash + 0.02 * u + 0.02 * u**2 + 0.01 * u**3


h = 50e-6
a = -np.diff(np.r_[0.0, w, 0.0]) * (F(t + h) - F(t - h)) / 2
L = np.abs(np.cumsum(a)[:-1]).sum()
q0 = (0.01**2 - noise) / (4 * L**2)
assert abs(a.sum()) < 1e-12 and 0.108 < q0 < 0.109


def cdf(n, q):
    k = np.arange(1, n + 1)
    ratio = (n - k + 1) * q / (k * (1 - q))
    result = np.cumsum((1 - q) ** n * np.r_[1.0, np.cumprod(ratio)])
    assert abs(result[-1] - 1) < 1e-12
    return result


alpha = 0.05
first = np.ceil(np.log([alpha, alpha / 6]) / np.log1p(-q0)).astype(int)
print("q0, zero-flip minimum n (joint, Bonferroni)", q0, first)
assert np.all((1 - q0) ** first <= [alpha, alpha / 6])
assert np.all((1 - q0) ** (first - 1) > [alpha, alpha / 6])
print(
    "n allowed_joint allowed_bonf false_boundary naive_boundary power_joint power_bonf"
)
for n in (32, 64, 128, 256, 512, 1024):
    null = cdf(n, q0)
    c, b = (
        np.searchsorted(null, level, side="right") - 1 for level in (alpha, alpha / 6)
    )
    assert c >= b and null[c] <= alpha < null[c + 1]
    naive = int(n * q0)
    good = cdf(n, 0.05)
    power = good[c] ** 6
    bonf = good[b] ** 6 if b >= 0 else 0.0
    assert power >= bonf and null[naive] > alpha
    print(n, c, b, *(f"{x:.6f}" for x in (null[c], null[naive], power, bonf)))
    if n == 128:
        rng = np.random.default_rng(153)
        trials = 200000
        bad = rng.binomial(n, 0.11, trials)
        # All six flip counts coincide for the worst mixture in 152.
        observed = (bad <= c).mean()
        expected = cdf(n, 0.11)[c]
        independent = (rng.binomial(n, 0.05, (trials, 6)).max(axis=1) <= c).mean()
        rmse = np.sqrt(noise + 4 * 0.11 * L**2)
        assert rmse > 0.01 and expected <= alpha
        assert abs(observed - expected) < 0.002 and abs(independent - power) < 0.004
        print(
            "bad RMSE pct, theory, MC, naive, good MC",
            rmse * 100,
            expected,
            observed,
            cdf(n, 0.11)[naive],
            independent,
        )
        print("repeat-until-pass x10", 1 - (1 - expected) ** 10)
        assert 1 - (1 - expected) ** 10 > alpha
