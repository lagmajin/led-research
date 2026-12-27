"""Bounded post-gain pedestal for synthetic xenon flash photometry."""
import numpy as np

rng = np.random.default_rng(145)
tau = np.array([0.1, 1.0])  # ms
power = np.array([0.45, 0.55])  # lx s
t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
A = -np.diff(np.exp(-np.maximum(t[:, None], 0) / tau), axis=0)
B = np.column_stack([np.diff(t**k) / k for k in (1, 2, 3)])
M = np.column_stack([A, B, np.eye(6)[:, 1]])
w = np.linalg.solve(M.T, [1, 1, 0, 0, 0, 1])
delta = np.linspace(-0.010, 0.010, 2001)
F = -np.expm1(-np.maximum(t - delta[:, None], 0)[..., None] / tau) @ power
e = np.diff(F, axis=1)
assert np.max(abs(e @ w - 1)) < 1e-12
levels = 2.0 ** np.arange(-1, 4)
grid = np.array(np.meshgrid(*([levels] * 6))).reshape(6, -1).T
valid = grid[(grid * e.max(axis=0) <= 0.22).all(axis=1)]
assert len(valid) == 240
sigma = 1e-4 / np.sqrt(3)
bound = 1e-3
v = w / valid
worst = np.hypot(sigma * np.linalg.norm(v, axis=1), bound * v.sum(axis=1))
maximum = valid.max(axis=0)
best = valid[worst.argmin()]
print("max", maximum, "best", best, "valid", len(valid))
samples = rng.normal(0, sigma, (200000, 7))
print("mode bias_pct sd_pct rmse_pct simulated_rmse_pct independent_bias_pct")
results = []
for name, g, dark in [
    ("maximum", maximum, False),
    ("robust", best, False),
    ("maximum_dark", maximum, True),
]:
    a = w / g
    c = a.sum()
    bias = bound * c * (not dark)
    sd = sigma * np.hypot(np.linalg.norm(a), c * dark)
    rmse = np.hypot(bias, sd)
    trial = samples[:, :6] @ a - dark * c * samples[:, 6] + bias
    measured = np.sqrt(np.mean(trial**2))
    assert abs(trial.mean() - bias) < 6 * sd / np.sqrt(len(trial))
    assert abs(trial.std() / sd - 1) < 6 / np.sqrt(2 * len(trial))
    for offset in [-bound, bound]:
        recovered = (e * g + offset) @ a - dark * c * offset
        assert np.max(abs(recovered - 1 - bias * offset / bound)) < 1e-12
    counter = bound * np.sign(a)
    peak = bound * abs(a).sum()
    assert np.isclose((e[0] * g + counter) @ a - 1, peak)
    print(name, *(f"{100*x:.7f}" for x in [bias, sd, rmse, measured, peak]))
    results.append(rmse)
assert np.isclose(results[1], worst.min()) and results[1] < results[0]
print("reduction_pct", 100 * (1 - results[1] / results[0]))
