"""Post-gain baseline drift on a synthetic xenon flash, readout time != gate time."""
import numpy as np

rng = np.random.default_rng(146)
t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32  # ms
tau = np.array([0.1, 1.0])
power = np.array([0.45, 0.55])  # lx s
A = -np.diff(np.exp(-np.maximum(t[:, None], 0) / tau), axis=0)
B = np.column_stack([np.diff(t**k) / k for k in (1, 2, 3)])
M = np.column_stack([A, B, np.eye(6)[:, 1]])
w = np.linalg.solve(M.T, [1, 1, 0, 0, 0, 1])
delta = np.linspace(-0.010, 0.010, 2001)
F = -np.expm1(-np.maximum(t - delta[:, None], 0)[..., None] / tau) @ power
e = np.diff(F, axis=1)
assert np.max(abs(e @ w - 1)) < 1e-12

x = np.arange(1., 7) / 7  # normalized readout times of stored gate values
g = np.array([8., .5, 1., 1., 2., 4.])
assert np.max(e * g) < .22
a = w / g
c, m = a.sum(), a @ x
u = m / c
assert 0 < u < x[0]
sigma = 1e-4 / np.sqrt(3)
draws = rng.normal(0, sigma, (200000, 8))
print("c m dark_time", c, m, u)
print("name reads affine_bias_pct sd_pct rmse_pct simulated_rmse_pct bowed_bias_pct")
errors = {}
for name, times, coeff in [
    ("early", [0], [c]),
    ("timed", [u], [c]),
    ("pair", [0, 1], [c-m, m]),
]:
    z = np.r_[x, times]
    v = np.r_[a, -np.array(coeff)]
    assert abs(v.sum()) < 1e-12
    drift = 1e-3 * (2*z-1)
    bias = drift @ v
    bow = 4e-3 * z*(1-z)
    for offset in (drift, -drift, bow):
        measured = (e*g + offset[:6]) @ a + offset[6:] @ v[6:]
        assert np.max(abs(measured - 1 - offset @ v)) < 1e-12
    sd = sigma * np.linalg.norm(v)
    errors[name] = np.hypot(sd, bias)
    trial = draws[:, :len(v)] @ v + bias
    assert abs(trial.mean() - bias) < 6*sd/np.sqrt(len(trial))
    assert abs(trial.std()/sd - 1) < 6/np.sqrt(2*len(trial))
    sim = np.sqrt(np.mean(trial**2))
    if name != "early":
        assert abs(bias) < 1e-12 and abs(bow @ v) > .001
    print(name, len(v), *(f"{100*b:.7f}" for b in [bias, sd, errors[name], sim, bow @ v]))
assert errors["pair"] < errors["timed"] < errors["early"]
g[-1] = 2
a2 = w/g
u2 = (a2 @ x) / a2.sum()
assert u2 < 0
print("timed_vs_pair_saved_reads_pct", 100*(8-7)/8)
print("alternative_time", u2, "minimum_abs_affine_bias_pct", 100*2e-3*abs(a2@x))
