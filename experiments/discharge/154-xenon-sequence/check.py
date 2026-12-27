"""Finite-horizon first-crossing probabilities for the xenon jitter test."""
import numpy as np

# Reproduce experiment 153's calibration without importing other experiments.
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
alpha, horizon = 0.05, 512


def step(v, q):
    return np.convolve(v, [1 - q, q])


def design(stride, naive=False):
    # Spend alpha * n / horizon cumulatively; never charge for past crossings twice.
    v = np.ones(1)
    spent = 0.0
    cuts = {}
    for n in range(1, horizon + 1):
        v = step(v, q0)
        if n % stride:
            continue
        budget = alpha if naive else alpha * n / horizon - spent
        c = np.searchsorted(v.cumsum(), budget, side="right") - 1
        cuts[n] = c
        if not naive:
            spent += v[: c + 1].sum()
            v[: c + 1] = 0
            assert abs(spent + v.sum() - 1) < 1e-12
            assert spent <= alpha * n / horizon + 1e-12
    return cuts


def crossing(cuts, q):
    v = np.ones(1)
    hit = np.zeros(horizon)
    for n in range(1, horizon + 1):
        v = step(v, q)
        c = cuts.get(n, -1)
        hit[n - 1] = v[: c + 1].sum()
        v[: c + 1] = 0
    assert abs(hit.sum() + v.sum() - 1) < 1e-12
    return hit.cumsum()


print("q0, bad RMSE pct", q0, 100 * np.sqrt(noise + 4 * 0.11 * L**2))
print("stride, final cut, boundary, bad, good, mean N, sd N, saved pct")
for stride in (512, 128, 64, 1):
    cuts = design(stride)
    bound, bad, good = (crossing(cuts, q) for q in (q0, 0.11, 0.05))
    # Independent good pairs, stop once each has crossed at least once.
    survival = np.r_[1.0, 1 - good[:-1] ** 6]
    mean = survival.sum()
    sd = np.sqrt((survival @ (2 * np.arange(horizon) + 1)) - mean**2)
    print(stride, cuts[horizon], *(f"{x:.6f}" for x in (
        bound[-1], bad[-1], good[-1] ** 6, mean, sd, 100 * (1 - mean / horizon)
    )))
    assert bad[-1] <= bound[-1] <= alpha
    if stride == horizon:
        assert cuts[horizon] == 43 and mean == horizon and sd == 0
    if stride == 64:
        print("cuts", list(cuts.values()))
        assert mean < horizon and good[-1] ** 6 > 0.9
        naive = crossing(design(stride, True), 0.11)[-1]
        assert naive > alpha
        print("naive bad", naive)
        rng = np.random.default_rng(154)
        trials = 50000
        counts = np.zeros((trials, 7), dtype=int)
        passed = np.zeros_like(counts, dtype=bool)
        N = np.full(trials, horizon)
        for n, c in cuts.items():
            counts += rng.binomial(stride, [0.11] + [0.05] * 6, counts.shape)
            passed |= counts <= c
            N[passed[:, 1:].all(axis=1)] = np.minimum(N[passed[:, 1:].all(axis=1)], n)
        mc = [passed[:, 0].mean(), passed[:, 1:].all(axis=1).mean(), N.mean(), N.std()]
        print("MC bad good mean sd", mc)
        assert np.all(np.abs(np.array(mc) - [bad[-1], good[-1] ** 6, mean, sd])
                      < [0.004, 0.004, 2.0, 2.0])
