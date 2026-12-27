"""Calibrating when pass events can correlate. NumPy only."""

import numpy as np

q0 = 0.1081754932
cuts = [0, 3, 8, 12, 17, 21, 26, 32]
delta = 0.05


def binomial(n, p):
    pmf = np.ones((len(p), 1))
    for _ in range(n):
        pmf = np.pad(pmf * (1 - p[:, None]), ((0, 0), (0, 1))) + np.pad(
            pmf * p[:, None], ((0, 0), (1, 0))
        )
    assert np.allclose(pmf.sum(1), 1)
    return pmf


def passage(r):
    block = binomial(64, r)
    f = np.zeros((len(r), 9))
    v = np.zeros((len(r), 33))
    v[:, 0] = 1
    for stage, c in enumerate(cuts, 1):
        w = np.zeros_like(v)
        for k in range(33):
            w[:, k:] += v[:, : 33 - k] * block[:, k, None]
        f[:, stage] = f[:, stage - 1] + w[:, : c + 1].sum(1)
        w[:, : c + 1] = 0
        v = w
    return f


grid = np.linspace(0, 1, 2001)
signal = np.maximum(0, 1 - grid - delta)
B = passage(q0 * signal)[:, -1]
bad = passage(0.11 * signal)[:, -1]
assert np.all(np.diff(B) >= -1e-13)
good = passage(np.array([0.05 * 0.85]))[0] ** 6
tail = 1 - good[:-1]
print(
    "n cut robust bound product_bound12 robust12 bad12 good_goodpass total_if_calibrated sd"
)
for n in [64, 80, 96, 112, 128]:
    C = binomial(n, grid).cumsum(1)
    assert np.all(np.diff(C, axis=0) <= 1e-12)
    bounds = np.minimum(C[:-1], B[1:, None]).max(0)
    c = np.flatnonzero(bounds <= 0.05)[-1]
    total = n + 64 * tail.sum()
    sd = 64 * np.sqrt(tail @ (2 * np.arange(8) + 1) - tail.sum() ** 2)
    p = C[200, c] ** 6 * good[-1]
    risk = np.minimum(C[:, 12], bad)
    print(
        n,
        c,
        *[
            f"{x:.8f}"
            for x in (
                bounds[c],
                (C[:-1, 12] * B[1:]).max(),
                bounds[12],
                risk.max(),
                p,
                total,
                sd,
            )
        ],
    )
    if n == 64:
        i = risk.argmax()
        print(
            "m, B_bad, C12, Cnew, product12, worst12, worstnew, good12",
            grid[i],
            bad[i],
            C[i, 12],
            C[i, c],
            C[i, 12] * bad[i],
            risk[i],
            min(C[i, c], bad[i]),
            C[200, 12] ** 6 * good[-1],
        )
        assert risk[i] > 0.05 and (C[:-1, 12] * B[1:]).max() < 0.05
        assert bounds[c] <= 0.05 < bounds[c + 1]
        # Coupled marginal event draws on a common unit interval.
        u = np.random.default_rng(158).random(200000)
        truth = np.array([min(C[i, k], bad[i]) for k in (12, c)])
        mc = np.array([((u < C[i, k]) & (u < bad[i])).mean() for k in (12, c)])
        sem = np.sqrt(truth * (1 - truth) / len(u))
        print("MC, SD of mean", mc, sem)
        assert np.all(np.abs(mc - truth) < 5 * sem)
    if n == 64:
        assert c == 4 and p < 0.00011 and total < 512
        print("savings %", 100 * (512 - total) / 512)
    if n == 128:
        assert c == 12 and p < 0.012
