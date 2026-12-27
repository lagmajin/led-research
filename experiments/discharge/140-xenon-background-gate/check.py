"""Five integrations in 0.75 ms, unknown quadratic ambient, synthetic."""
import numpy as np


def design(widths, pre):
    t = (np.cumsum(np.r_[0, widths]) - (widths[0] if pre else 0)) / 32
    flash = -np.diff(np.exp(-np.maximum(t[:, None], 0) / [0.1, 1.0]), axis=0)
    return np.column_stack([flash, *(np.diff(t**j) / j for j in (1, 2, 3))])


def schedules(n, k):
    if k == 1:
        yield [n]
    else:
        for i in range(1, n - k + 2):
            for tail in schedules(n - i, k - 1):
                yield [i, *tail]


sigma = 1e-4 / np.sqrt(3)
rng = np.random.default_rng(140)
target = np.array([1., 1., 0., 0., 0.])
signal = np.array([.45, .55, .020, .040, .030/.75**2])
print("pre widths count SD% trialSD% trialmean% bias_1lx%")
best = []
for pre in [False, True]:
    ticks = np.array(list(schedules(24, 5)))
    a = np.stack([design(w, pre) for w in ticks])
    assert np.all(np.linalg.matrix_rank(a) == 5)
    weights = np.linalg.solve(a.transpose(0, 2, 1), np.broadcast_to(target, (len(a), 5))[..., None])[..., 0]
    sd = np.linalg.norm(weights, axis=1) * sigma
    j = np.argmin(sd)
    w = weights[j]
    np.testing.assert_allclose(a[j].T @ w, target, atol=1e-11, rtol=0)
    y = a[j] @ signal
    noise = rng.normal(0, sigma, (200000, 5))
    err = (y + noise) @ w - 1
    assert abs(err.mean()) < .01 * sd[j] and abs(err.std()/sd[j]-1) < .01
    # A 1 lx discontinuity in the pre-flash ambient; post-flash unaffected.
    bad = y.copy()
    if pre:
        bad[0] += .001 * ticks[j, 0] / 32
    bias = bad @ w - 1
    best.append((sd[j], bias))
    print(pre, ticks[j], len(ticks), *(f"{z*100:.6f}" for z in [sd[j], err.std(), err.mean(), bias]))
s0, s1 = best[0][0], best[1][0]
b = abs(best[1][1])
assert s1 < s0 and b > 0
limit = np.sqrt(s0*s0 - s1*s1)/b
print("SD saving %, mismatch threshold lx", 100*(1-s1/s0), limit)
print("RMSE at 30 lx %", 100*s0, 100*np.hypot(s1, 30*b))
print("RMSE at 700 lx %", 100*s0, 100*np.hypot(s1, 700*b))
assert 30 < limit < 700
