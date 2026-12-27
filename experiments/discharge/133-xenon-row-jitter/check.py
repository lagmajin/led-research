"""Row covariance for a single jittered exponential xenon pulse, time in us."""

import numpy as np

TAU, W, J, PITCH = 1.0, 1.5, 0.2, 0.5
N = 1080
A = (np.arange(N) - N // 2) * PITCH
rng = np.random.default_rng(133)


def capture(s, a=A):
    t = (np.asarray(s)[..., None] - a) / TAU
    return np.exp(np.minimum(t, 0)) - np.exp(np.minimum(t - W / TAU, 0))


def segments(mu):
    left, right = mu - J, mu + J
    knots = np.unique(np.r_[A, A + W])
    edges = np.r_[left, knots[(left < knots) & (knots < right)], right]
    return list(zip(edges[:-1], edges[1:]))


def factors(mu):
    # Conditional moments within each interval. Columns generate covariance.
    parts = []
    for l, h in segments(mu):
        t = (l + h) / 2 - A
        x = (h - l) / TAU
        m = np.sinh(x / 2) / (x / 2)
        v = np.sinh(x) / x - m * m
        b = np.exp(np.minimum(t / TAU, 0)) * (t < 0) - np.exp(
            np.minimum((t - W) / TAU, 0)
        ) * (t < W)
        parts.append(((h - l) / (2 * J), capture((l + h) / 2) + b * (m - 1), b * np.sqrt(v)))
    mean = sum(p * y for p, y, _ in parts)
    cols = [np.sqrt(p) * z for p, _, z in parts]
    if len(parts) == 2:
        (p, y, _), (q, u, _) = parts
        cols.append(np.sqrt(p * q) * (y - u))
    else:
        assert len(parts) == 1
    return mean, np.stack(cols, axis=1)


def quadrature(mu):
    node, weight = np.polynomial.legendre.leggauss(16)
    ys, ws = [], []
    for l, h in segments(mu):
        ys.append(capture((l + h + node * (h - l)) / 2))
        ws.append(weight * (h - l) / (4 * J))
    y = np.vstack(ys)
    w = np.concatenate(ws)
    mean = w @ y
    return mean, ((y - mean).T * w) @ (y - mean)


print("mu intervals rank max_mean_err max_cov_err rank1_abs_p50 p95 max rel_F")
for mu in (0.75, 0.50):
    m, f = factors(mu)
    cov = f @ f.T
    mq, reference = quadrature(mu)
    delta = np.max(abs(m - mq)), np.max(abs(cov - reference))
    assert max(delta) < 1e-13
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    rank = int(np.sum(s > 1e-12))
    assert rank == len(segments(mu))
    residual = reference - np.outer(u[:, 0], u[:, 0]) * s[0] ** 2
    rel = np.linalg.norm(residual) / np.linalg.norm(reference)
    active = np.diag(reference) > 1e-10
    err = abs(residual[np.ix_(active, active)])
    print(mu, len(segments(mu)), rank, *delta, *np.percentile(err, [50, 95, 100]), rel)
    assert rel < 1e-12 if mu == 0.75 else rel > 0.01

mu = 0.75
_, f = factors(mu)
print("rows corr sd_shared sd_independent sd_mc_shared sd_mc_independent")
for r in (541, 543):
    rows = [540, r]
    v = f[rows, 0]
    rho = np.prod(v) / np.prod(abs(v))
    sd = abs(v.mean())
    wrong = np.linalg.norm(v) / 2
    s = rng.uniform(mu - J, mu + J, size=(131072, 2))
    shared = capture(s[:, 0], A[rows]).mean(axis=1).std()
    independent = np.mean(capture(s, A[rows]).diagonal(axis1=1, axis2=2), axis=1).std()
    np.testing.assert_allclose([shared, independent], [sd, wrong], rtol=0.008)
    assert sd > wrong if r == 541 else sd < wrong
    print(540, r, rho, sd, wrong, shared, independent)
print("dense to factor float64 bytes, reduction %", 8 * N**2, 8 * N, 100 * (1 - 1 / N))
