"""Analytic two-decay gate and its joint row/XYZ covariance factor."""

from pathlib import Path
import runpy

import numpy as np


ref = runpy.run_path(str(Path(__file__).resolve().parents[1] / "131-xenon-spectral-tail/check.py"))
p, q = ref["basis"]  # Y=1 baseline and signed Y=0 perturbation
cmf = ref["cmf"]
weights = np.array([0.45, 0.55])
tau = np.array([0.1, 1.0])
start = (np.arange(1080) - 540) * 0.5
stop = start + 1.5
rng = np.random.default_rng(135)


def trial(mu, variable):
    low, high = mu - 0.2, mu + 0.2
    edges = np.unique(np.r_[start, stop])
    knots = edges[(edges > low) & (edges < high)]
    spd = weights[:, None] * p + variable * weights[0] * np.stack([q, -q])
    assert spd.min() > 0
    np.testing.assert_allclose(spd.sum(0), p, atol=1e-15, rtol=0)
    basis = spd @ cmf
    np.testing.assert_allclose(basis[:, 1], weights, atol=1e-14, rtol=0)
    u, sv, vt = np.linalg.svd(basis, full_matrices=False)
    k = int((sv > 1e-12).sum())
    assert k == 1 + variable

    def tail(t, e):
        return np.exp(np.minimum((t[:, None, None] - e[:, None]) / tau, 0))

    def direct(t):
        gates = tail(t, start) - tail(t, stop)
        return (gates @ basis).reshape(len(t), -1)

    def coef(e):
        a = np.exp(np.minimum((low - e[:, None]) / tau, 0)) * (e >= high)[:, None]
        cols = [a[:, None, :] * basis.T]
        for edge in knots:
            cols.append((e == edge)[:, None, None] * vt[:k].T)
        return np.concatenate(cols, axis=2).reshape(len(e) * 3, -1)

    def features(t):
        a = [np.expm1((t[:, None] - low) / tau)]
        for i in range(len(knots)):
            a.append((tail(t, knots)[:, i] - 1) @ (u[:, :k] * sv[:k]))
        return np.column_stack(a)

    def integrate(n):
        x, w = np.polynomial.legendre.leggauss(n)
        bounds = np.r_[low, knots, high]
        d = np.diff(bounds)[:, None] / 2
        return (bounds[:-1, None] + d * (x + 1)).ravel(), (w * d / (high - low)).ravel()

    b = coef(start) - coef(stop)
    t = np.r_[low, high, knots, rng.uniform(low, high, size=64)]
    pred = direct(t[:1]) + (features(t) - features(t[:1])) @ b.T
    err = np.max(abs(pred - direct(t)))
    assert err < 1e-13
    # Independent spectral sum on nonzero gates near the trigger.
    rows = np.arange(537, 545)
    gates = tail(t, start[rows]) - tail(t, stop[rows])
    xyz = (gates @ spd) @ cmf
    np.testing.assert_allclose(xyz, pred.reshape(len(t), -1, 3)[:, rows], rtol=0, atol=1e-13)
    t, w = integrate(12)
    h = features(t)
    f = b @ np.linalg.qr((h - w @ h) * np.sqrt(w[:, None]), mode="r").T
    rank = (np.linalg.svd(f, compute_uv=False) > 1e-12).sum()
    assert rank == 2 + k * len(knots)
    t, w = integrate(20)
    y = direct(t)
    z = (y - w @ y) * np.sqrt(w[:, None])
    max_cov = 0
    for j in range(0, len(f), 128):
        block = slice(j, j + 128)
        max_cov = max(max_cov, abs(f[block] @ f.T - z[:, block].T @ z).max())
    assert max_cov < 1e-13
    print(
        "mu variable rank(B) rank(cov) XYZ_max cov_max",
        mu,
        variable,
        k,
        rank,
        f"{err:.3g}",
        f"{max_cov:.3g}",
    )
    return f


for mu in (0.75, 0.5):
    fixed = trial(mu, 0)
    varying = trial(mu, 1)
    fy, vy = fixed[1::3], varying[1::3]
    np.testing.assert_allclose(fy @ fy.T, vy @ vy.T, atol=1e-13, rtol=0)
    active = np.sum(vy**2, axis=1) > 1e-10
    a, b = [v[np.repeat(active, 3)] for v in (fixed, varying)]
    diff = abs(a @ a.T - b @ b.T)
    rel = np.linalg.norm(diff) / np.linalg.norm(b @ b.T)
    assert rel > 0.01
    print(
        "fixed covariance rel_F p50 p95 max",
        *(f"{v:.7g}" for v in [rel, *np.percentile(diff, [50, 95, 100])]),
    )
    # Residual Z - (Z/Y)_full * Y vanishes for a pulse of fixed colour.
    for v in (fixed, varying):
        sd = np.linalg.norm(v[2::3] - (p @ cmf[:, 2]) * v[1::3], axis=1)
        print("Z residual max sd, row", f"{sd.max():.7g}", sd.argmax() if sd.max() > 1e-12 else "-")
        assert (sd.max() < 1e-12) == (v is fixed)

n = 1080 * 3
for cols in (2, 4):
    print("dense bytes factor bytes saving %", n * n * 8, n * cols * 8, f"{100 * (1 - cols / n):.5f}")
