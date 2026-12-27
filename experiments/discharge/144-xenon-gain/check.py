"""Xenon gate gain scheduling under bounded timing error. Synthetic units lx s."""
import numpy as np

rng = np.random.default_rng(144)
tau = np.array([0.1, 1.0])  # ms
energy = np.array([0.45, 0.55])
t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
a = -np.diff(np.exp(-np.maximum(t[:, None], 0) / tau), axis=0)
b = np.column_stack([np.diff(t**k) / k for k in (1, 2, 3)])
A = np.column_stack([a, b, np.eye(6)[:, 1]])
goal = [1, 1, 0, 0, 0, 1]
w = np.linalg.solve(A.T, goal)
assert np.max(abs(A.T @ w - goal)) < 1e-12
delta = np.linspace(-0.010, 0.010, 2001)
F = -np.expm1(-np.maximum(t - delta[:, None], 0)[..., None] / tau) @ energy
e = np.diff(F, axis=1)
assert np.max(abs(e @ w - 1)) < 1e-12
peak = e[[0, -1]].max(axis=0)
assert np.allclose(peak, e.max(axis=0))
gains = 2.0 ** np.arange(-1, 4)
limit = 0.22
sd = 1e-4 / np.sqrt(3)
schedule = np.max(np.where(gains[:, None] * peak <= limit, gains[:, None], 0), axis=0)
assert schedule.min() == 0.5
choices = np.array(np.meshgrid(*([gains] * 6))).reshape(6, -1).T
valid = choices[(choices * peak <= limit).all(axis=1)]
assert np.isclose(np.linalg.norm(w / schedule), np.linalg.norm(w / valid, axis=1).min())
print("peak", peak, "gains", schedule, "candidates", len(choices), "valid", len(valid))
print("mode worst_abs_bias_pct SD_pct MC_SD_pct")
noise = rng.normal(0, sd, size=(200000, 6))
for name, g, front in [
    ("unity", np.ones(6), np.inf),
    ("fixed", np.full(6, schedule.min()), np.inf),
    ("scheduled", schedule, np.inf),
    ("upstream", schedule, limit),
]:
    bias = np.minimum(np.minimum(e, front) * g, limit) @ (w / g) - 1
    sigma = sd * np.linalg.norm(w / g)
    mc = noise @ (w / g)
    assert abs(mc.mean()) < 6 * sigma / np.sqrt(len(mc))
    assert abs(mc.std() / sigma - 1) < 6 / np.sqrt(2 * len(mc))
    maximum = np.max(abs(bias))
    if name in ("unity", "upstream"):
        assert maximum > 0.05
    else:
        assert maximum < 1e-12
    print(name, *(f"{100*x:.8f}" for x in (maximum, sigma, mc.std())))
print("SD reduction vs fixed_pct", 100*(1 - np.linalg.norm(w/schedule)/np.linalg.norm(w/0.5)))
assert np.linalg.norm(w/schedule) < np.linalg.norm(w/0.5)
