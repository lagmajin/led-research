"""Residual fractional clock error after nominal calibration. Synthetic xenon."""
import numpy as np

t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
tau = np.array([0.1, 1.0])
v = np.maximum(t[:, None], 0) / tau
e = np.exp(-v)
m = np.c_[-np.diff(e, axis=0), np.diff(t), np.diff(t**2), np.diff(t**3), np.eye(6)[:, 1]]
target = np.array([1., 1., 0., 0., 0., 1.])
w = np.linalg.solve(m.T, target)
assert np.max(abs(w @ m - target)) < 1e-12
sd = np.linalg.norm(w) * 1e-4 / np.sqrt(3)
limit = .01
bias_budget = np.sqrt(limit**2 - sd**2)
dmax = .01
assert dmax < t[2] * .99
slope = w @ np.diff(v * e, axis=0)
curvature = abs(np.diff(np.r_[0., w, 0.])) @ (v**2 * np.exp(-.99 * v))
print("sd_pct bias_budget_pct slopes curvature_bounds")
print(sd * 100, bias_budget * 100, slope, curvature)
# Independent evaluation of integrated signals, including background.
ppm = np.arange(-10000, 10001)
u = (1 + ppm[:, None] * 1e-6) * t
bg = .02 * u + .02 * u**2 + .01 * u**3
observed = []
for delta in np.linspace(-dmax, dmax, 21):
    f = -np.expm1(-np.maximum(u - delta, 0)[..., None] / tau)
    observed.append(w @ np.diff(f + bg[..., None], axis=1) - 1)
observed = np.array(observed)
r = ppm[10000:] * 1e-6
print("case certified_ppm grid_pass_ppm grid_fail_ppm max_RMSE_pct_at_2000 bound_pct_at_2000")
for label, mixes in [('fixed', np.array([[.45, .55]])), ('any', np.eye(2))]:
    mix_error = np.max(abs(observed @ mixes.T), axis=(0, 2))
    worst = np.maximum(mix_error[10000:], mix_error[10000::-1])
    coeff = np.exp(dmax / tau) * (r[:, None] * abs(slope) + .5 * r[:, None]**2 * curvature)
    bound = (coeff @ mixes.T).max(axis=1)
    assert np.all(worst <= bound + 1e-12)
    certified = np.flatnonzero(bound <= bias_budget)[-1]
    fail = np.flatnonzero(worst > bias_budget)[0]
    assert certified < fail
    rmse = 100 * np.hypot(sd, worst[2000])
    print(label, certified, fail - 1, fail, rmse, 100 * np.hypot(sd, bound[2000]))
    if label == 'fixed':
        fixed = certified
    else:
        assert fail < fixed
rng = np.random.default_rng(149)
noise = rng.normal(0, 1e-4 / np.sqrt(3), (100000, 6)) @ w
bias = observed[-1, 12000, 0]
sample = np.sqrt(np.mean((bias + noise)**2))
theory = np.hypot(sd, bias)
assert abs(noise.mean()) < .015 * sd and abs(sample / theory - 1) < .01
print("fast 2000ppm theory MC_RMSE_pct", 100 * theory, 100 * sample)

# For the fixed mixture, bound the combined signed slope before taking abs.
a = .45 * abs(slope[0])
b = .55 * slope[1]
assert slope[0] < 0 < slope[1]
assert a * np.exp(-dmax / tau[0]) > b * np.exp(dmax / tau[1])
assert tau[0] < tau[1]
gain = np.exp(dmax / tau)
signed = a * gain[0] - b * gain[1]
safe = r * signed + .5 * r**2 * ((gain * curvature) @ [.45, .55])
better = np.flatnonzero(safe <= bias_budget)[-1]
assert better > 2000 > fixed
actual = np.max(abs(observed @ [.45, .55]), axis=0)
assert np.all(actual <= safe[abs(ppm)] + 1e-12)
print('fixed signed certified_ppm RMSE_bound_pct_at_2000', better, 100*np.hypot(sd,safe[2000]))
