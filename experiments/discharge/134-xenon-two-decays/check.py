"""Compare centered feature factors with direct exposure integration."""

import numpy as np

N = 1080
OPEN = (np.arange(N) - 540) * 0.5
CLOSE = OPEN + 1.5
J = 0.2
F = np.array([0.45, 0.55])
rng = np.random.default_rng(134)


def direct(t, tau):
    def primitive(edge):
        arg = (t[..., None, None] - edge[:, None]) / tau
        return np.exp(np.minimum(arg, 0.0)) @ F

    return primitive(OPEN) - primitive(CLOSE)


def trial(mu, tau):
    lo, hi = mu - J, mu + J
    edges = np.unique(np.r_[OPEN, CLOSE])
    knots = edges[(edges > lo) & (edges < hi)]
    # Coefficients of the nonconstant terms only.
    coeff = np.column_stack(
        [
            F
            * (
                np.exp(np.minimum((lo - OPEN[:, None]) / tau, 0)) * (OPEN[:, None] >= hi)
                - np.exp(np.minimum((lo - CLOSE[:, None]) / tau, 0)) * (CLOSE[:, None] >= hi)
            ),
            *[(OPEN == e).astype(float) - (CLOSE == e) for e in knots],
        ]
    )

    def features(t):
        v = np.exp((t[:, None] - lo) / tau) - 1
        return np.column_stack(
            [v, *[np.exp(np.minimum((t[:, None] - e) / tau, 0)) @ F - 1 for e in knots]]
        )

    def integrate(n):
        x, w = np.polynomial.legendre.leggauss(n)
        bounds = np.r_[lo, knots, hi]
        d = np.diff(bounds)[:, None] / 2
        return (bounds[:-1, None] + d * (x + 1)).ravel(), (w * d / (2 * J)).ravel()

    s, p = integrate(20)
    y = direct(s, tau)
    cov = (y - p @ y).T @ ((y - p @ y) * p[:, None])
    t, w = integrate(12)
    a = features(t)
    weighted = (a - w @ a) * np.sqrt(w[:, None])
    # QR avoids subtracting close second moments.
    fac = coeff @ np.linalg.qr(weighted, mode="r").T
    z = rng.uniform(lo, hi, size=96)
    pred = direct(np.asarray(lo), tau) + (features(z) - features(np.array([lo]))) @ coeff.T
    err = abs(pred - direct(z, tau)).max()
    check = abs(fac @ fac.T - cov).max()
    assert err < 1e-13 and check < 1e-13
    u, s, _ = np.linalg.svd(fac, full_matrices=False)
    rank = int(np.sum(s > 1e-12))
    assert rank == len(np.unique(tau)) + len(knots)
    active = np.diag(cov) > 1e-10
    print("tau_fast mu rank exposure_max cov_max", tau[0], mu, rank, f"{err:.3g}", f"{check:.3g}")
    for k in (1, 2):
        v = u[:, :k] * s[:k]
        diff = abs(cov - v @ v.T)
        rel = np.linalg.norm(diff) / np.linalg.norm(cov)
        q = np.percentile(diff[np.ix_(active, active)], [50, 95, 100])
        print("keep rel_F p50 p95 max", k, *(f"{x:.7g}" for x in (rel, *q)))
        assert (rel < 1e-10) == (k >= rank)


for fast, mu in [(1.0, 0.75), (0.1, 0.75), (0.1, 0.50)]:
    trial(mu, np.array([fast, 1.0]))
for k in (2, 3):
    print("dense bytes factor bytes saved%", N * N * 8, N * k * 8, f"{100 * (1 - k / N):.5f}")
