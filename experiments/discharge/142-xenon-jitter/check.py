"""Synthetic flash timing distributions at fixed RMS, 0.75 ms and six reads."""
import numpy as np

TAU = np.array([0.1, 1.0])
E = np.array([0.45, 0.55])
NOISE = 1e-4 / np.sqrt(3)
RMS = 10.0  # microseconds
rng = np.random.default_rng(142)


def solve(h):
    ticks = np.array([2, 2*h, 2, 8-h, 8-h, 4])
    t = (np.cumsum(np.r_[0, ticks]) - 2 - h) / 32
    assert t[-1] - t[0] == .75 and np.all(ticks > 0)
    a = -np.diff(np.exp(-np.maximum(t[:, None], 0) / TAU), axis=0)
    cols = [np.diff(t**k)/k for k in (1, 2, 3)]
    matrix = np.column_stack([a, *cols, np.eye(6)[:, 1]])
    goal = np.array([1., 1., 0., 0., 0., 1.])
    w = np.linalg.solve(matrix.T, goal)
    assert np.max(abs(matrix.T @ w - goal)) < 1e-12
    return t, w


def bias(t, w, us):
    remain = sum(e*np.exp(-np.maximum(t-us[:, None]/1000., 0)/tau)
                 for tau, e in zip(TAU, E))
    return -np.diff(remain, axis=1) @ w - 1.


def gauss_rule(t, n):
    # Split at every clipped gate edge before integrating each smooth piece.
    edges = np.unique(np.clip(t*1000, -100, 100))
    x, w = np.polynomial.legendre.leggauss(n)
    half = np.diff(edges)[:, None]/2
    us = (edges[:-1, None]+half*(1+x)).ravel()
    p = (half*w).ravel()*np.exp(-.5*(us/RMS)**2)/(RMS*np.sqrt(2*np.pi))
    return us, p


def moments(t, w, us, p):
    assert abs(p.sum()-1) < 1e-10
    assert abs(p @ us) < 1e-9 and abs(p @ us**2 - RMS**2) < 1e-8
    b = bias(t, w, us)
    return np.array([p @ b, np.sqrt(p @ b**2 + NOISE**2*(w @ w))])


N = 400000
shift = rng.normal(0, RMS, N)
noise = rng.normal(0, NOISE, (N, 6))
table = []
print("half_us read_SD_pct bounded_RMSE_pct sparse_bias_pct sparse_RMSE_pct "
      "normal_bias_pct normal_RMSE_pct normal_MC_RMSE_pct")
for h in np.arange(.5, 3.01, .5):
    t, w = solve(h)
    assert np.max(abs(bias(t, w, np.linspace(-h*31.25, h*31.25, 101)))) < 1e-12
    bounded = moments(t, w, np.array([-10., 10.]), np.array([.5, .5]))
    sparse = moments(t, w, np.array([-40., 0., 40.]), np.array([1, 30, 1])/32)
    normal = moments(t, w, *gauss_rule(t, 48))
    check = moments(t, w, *gauss_rule(t, 80))
    assert np.max(abs(normal-check)) < 1e-10
    assert np.max(abs(w)) < 1000
    b = bias(t, w, shift)
    errors = b + noise @ w
    mc = np.sqrt(np.mean(errors**2))
    for values, theory in [(errors, normal[0]), (errors**2, normal[1]**2)]:
        assert abs(values.mean()-theory) < 7*values.std()/np.sqrt(N)
    row = np.r_[h*31.25, 100*np.r_[NOISE*np.linalg.norm(w), bounded[1], sparse, normal, mc]]
    print(*(f"{x:.6f}" for x in row))
    table.append(row)
a = np.array(table)
print("optimal_half_us bounded sparse normal", a[np.argmin(a[:, [2, 4, 6]], axis=0), 0])
assert np.array_equal(a[np.argmin(a[:, [2, 4, 6]], axis=0), 0],
                      [15.625, 46.875, 46.875])
assert a[1, 4] > 25 and a[1, 3] > 2
assert a[2, 6] < .5 and np.all(np.diff(a[:, 1]) > 0)
cost = sum(len(gauss_rule(solve(h)[0], 48)[0]) for h in np.arange(.5, 3.01, .5))
print("bias calls MC, quadrature, saved_pct", N*len(a), cost, 100*(1-cost/(N*len(a))))
