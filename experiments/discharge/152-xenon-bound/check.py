"""Worst-case timing error with known adjacent sign correlations."""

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
h = 50e-6


def F(u):
    flash = -np.expm1(-np.maximum(u[..., None], 0) / tau) @ p
    return flash + 0.02 * u + 0.02 * u**2 + 0.01 * u**3


# A column records a flip pattern. Both initial signs are equiprobable.
flip = (np.arange(64)[None, :] >> np.arange(6)[:, None]) & 1

s = np.cumprod(np.vstack([np.ones(64), 1 - 2 * flip]), axis=0).T
err = np.diff(F(t + h * s), axis=1) @ w - 1
opposite = np.diff(F(t - h * s), axis=1) @ w - 1
assert np.max(abs(err + opposite)) < 1e-12
cost = (err**2 + opposite**2) / 2


a = -np.diff(np.r_[0.0, w, 0.0]) * (F(t + h) - F(t - h)) / 2
P = np.cumsum(a)[:-1]
assert abs(a.sum()) < 1e-12 and np.all(P[1:] * P[:-1] < 0)
assert np.max(abs(err + np.diff(s, axis=1) @ P)) < 1e-12
L = np.abs(P).sum()
assert np.all(cost <= 4 * L * (np.abs(P) @ flip) + 1e-14)
assert abs(cost[-1] - 4 * L**2) < 1e-14
threshold = 1 - (0.01**2 - noise) / (2 * L**2)
print("prefix", P)
print("L, threshold", L, threshold)
print("r chain_pct worst_pct")
for r in [0.0, 0.6, 0.7, 0.783, 0.784, 0.8, 0.9, 1.0]:
    q = (1 - r) / 2
    worst = (1 - q) * cost[0] + q * cost[-1]
    assert abs(worst - 4 * q * L**2) < 1e-14
    prob = np.prod(np.where(flip, q, 1 - q), axis=0)
    assert np.allclose(flip @ prob, q)
    chain = prob @ cost
    assert chain <= worst + 1e-14
    print(r, *(f"{100 * np.sqrt(noise + v):.6f}" for v in [chain, worst]))
    if r == 0.7:
        assert chain + noise < 0.01**2 < worst + noise
assert 0.783 < threshold < 0.784
rng = np.random.default_rng(152)
n = 200000
sample = rng.choice([-1, 1], n) * err[
    63 * (rng.random(n) < 0.15).astype(int)
] + rng.normal(0, np.sqrt(noise), n)
print("MC r=.7 mean SD pct", sample.mean() * 100, sample.std() * 100)
assert (
    abs(sample.mean()) < 1e-4
    and abs(sample.std() / np.sqrt(noise + 0.6 * L**2) - 1) < 0.015
)
