"""Post-gain baseline drift on a synthetic xenon flash, readout time != gate time."""
import numpy as np

rng = np.random.default_rng(147)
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
mom = np.array([a @ x**j for j in range(4)])
c, m, q, r = mom
u = (q-m)/(m-c)
assert 0 < u < 1 and min(abs(x-u)) > .01
assert not np.isclose(c*q,m*m)
sigma = 1e-4 / np.sqrt(3)
draws = rng.normal(0, sigma, (200000, 9))
print("moments", mom, "u", u, "one residual", q-m*m/c)
print("method reads quadratic_bias_pct sd_pct rmse_pct simulated_rmse_pct cubic_bias_pct")
for label, points in [
    ("single", [m/c]), ("ends", [0., 1.]), ("timed", [u, 1.]),
    ("rounded", [round(32*u)/32, 1.]), ("triple", [0., .5, 1.])
]:
    z = np.r_[x, points]
    n = len(points)
    weights = np.linalg.solve(np.vander(points, n, increasing=True).T, mom[:n])
    v = np.r_[a, -weights]
    assert np.max(abs(v @ np.vander(z, 2, increasing=True))) < 1e-12
    bow = 4e-3*z*(1-z)
    cubic = 1e-3*z**3
    bias = v @ bow
    for offset in [bow, cubic]:
        pred = (e*g + offset[:6]) @ a - weights @ offset[6:]
        assert np.max(abs(pred-1-v@offset)) < 1e-12
    if label in ("timed", "triple"):
        assert abs(bias) < 1e-12 and abs(v @ cubic) > 1e-6
    else:
        assert abs(bias) > 1e-6
    sd = sigma*np.linalg.norm(v)
    trial = draws[:, :len(v)] @ v + bias
    assert abs(trial.mean()-bias) < 6*sd/np.sqrt(len(trial))
    assert abs(trial.std()/sd-1) < 6/np.sqrt(2*len(trial))
    print(label, len(v), *(f"{100*b:.7f}" for b in [
        bias, sd, np.hypot(sd, bias), np.sqrt(np.mean(trial**2)), v@cubic]))
print("saved reads pct", 100*(9-8)/9, "rounded u", round(32*u)/32)
