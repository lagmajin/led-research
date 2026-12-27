"""Exact edge-jitter moments for a synthetic xenon flash."""
import numpy as np

t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
tau = np.array([0.1, 1.0])
p = np.array([0.45, 0.55])
e = np.exp(-np.maximum(t[:, None], 0) / tau)
m = np.c_[-np.diff(e, axis=0), np.diff(t), np.diff(t**2), np.diff(t**3), np.eye(6)[:, 1]]
target = np.array([1., 1., 0., 0., 0., 1.])
w = np.linalg.solve(m.T, target)
assert np.max(abs(w @ m - target)) < 1e-12
c = -np.diff(np.r_[0., w, 0.])
sd = np.linalg.norm(w) * 1e-4 / np.sqrt(3)
signs = 2 * ((np.arange(128)[:, None] >> np.arange(7)) & 1) - 1


def integral(u):
    return (-np.expm1(-np.maximum(u[..., None], 0) / tau)) @ p + .02*u + .02*u**2 + .01*u**3


def coeff(ns):
    h = np.asarray(ns)[..., None] * 1e-6
    assert np.max(h) < np.diff(t).min() / 2
    return c * (integral(t+h) - integral(t-h)) / 2


def rms(ns):
    return np.hypot(sd, np.linalg.norm(coeff(ns), axis=-1))


print("ns common_pct jitter_only_pct independent_pct worst_abs_pct")
for ns in [0, 25, 50, 100, 200, 500, 1000]:
    a = coeff(ns)
    err = np.diff(integral(t + signs*ns*1e-6), axis=1) @ w - 1
    assert max(abs(err[[0, -1]])) < 1e-12
    assert abs(err.mean()) < 1e-12
    assert np.max(abs(err-signs@a)) < 1e-12
    assert abs(err.std()-np.linalg.norm(a)) < 1e-12
    assert abs(abs(err).max()-abs(a).sum()) < 1e-12
    print(ns, *(f"{100*x:.6f}" for x in [sd, err.std(), rms(ns), abs(err).max()]))

grid = rms(np.arange(1001))
first = np.flatnonzero(grid > .01)[0]
assert np.all(np.diff(grid)>0) and sd < .01 < grid[-1]
print("last pass, first fail ns", first-1, first, "RMSE pct", grid[first-1:first+1]*100)
rng = np.random.default_rng(150)
sample = 100000
noise = rng.normal(0, 1e-4 / np.sqrt(3), (sample,6)) @ w
observed = err[rng.integers(128, size=sample)] + noise
assert abs(observed.mean()) < .015*rms(ns)
assert abs(observed.std()/rms(ns)-1) < .01
print("MC mean, SD pct", observed.mean()*100, observed.std()*100)
