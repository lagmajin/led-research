"""Independent reference pulses and normal-flash testing, NumPy only."""

import numpy as np

N = 64
q0 = 0.1081754932
cuts = [0, 3, 8, 12, 17, 21, 26, 32]


def calibrate(m):
    """Columns are P(at most j missed reference events)."""
    v = np.ones((len(m), 1))
    for _ in range(N):
        v = np.pad(v * (1 - m[:, None]), ((0, 0), (0, 1))) + np.pad(
            v * m[:, None], ((0, 0), (1, 0))
        )
    assert np.allclose(v.sum(1), 1)
    return v.cumsum(axis=1)


def passage(r):
    """Advance by blocks of 64, carrying only counts <= the largest cut."""
    import math

    k = np.arange(33)
    b = (
        np.array([math.comb(64, int(i)) for i in k])
        * r[:, None] ** k
        * (1 - r[:, None]) ** (64 - k)
    )
    v = np.zeros_like(b)
    v[:, 0] = 1
    F = np.zeros((len(r), 9))
    for t, c in enumerate(cuts, 1):
        w = np.zeros_like(b)
        for j in k:
            w[:, j:] += v[:, : 33 - j] * b[:, j, None]
        F[:, t] = F[:, t - 1] + w[:, : c + 1].sum(1)
        w[:, : c + 1] = 0
        v = w
    return F


grid = np.linspace(0, 1, 2001)
cal = calibrate(grid)
bad = passage(q0 * (1 - grid))[:, -1]
bound = (cal[:-1] * bad[1:, None]).max(0)
cut = np.flatnonzero(bound < 0.05)[-1]
print(
    "cut upper lower next",
    cut,
    bound[cut],
    (cal[:, cut] * bad).max(),
    (cal[:, cut + 1] * bad).max(),
)
m = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
ok = calibrate(m)[:, cut]
b = passage(0.11 * (1 - m))[:, -1]
f = passage(0.05 * (1 - m)) ** 6
cost = 64 * (1 - f[:, :-1]).sum(1)
print(
    "m cal single naive bad joint bad joint good mean flashes if calibrated, total, reduction %"
)
for row in np.c_[
    m, ok, b, ok * b, ok**6 * f[:, -1], cost, cost + 64, 100 * (1 - (cost + 64) / 512)
]:
    print(*(f"{x:.6f}" for x in row))
bad11 = passage(0.11 * (1 - grid))[:, -1]
print("next .11 max", (cal[:, cut + 1] * bad11).max())
assert cut == 15 and bound[cut] < 0.05 and (cal[:, cut + 1] * bad).max() > 0.05
assert np.all(np.diff(bad) >= -1e-12) and np.all(np.diff(cal[:, cut]) <= 1e-12)
assert b[5] > 0.05 and ok[5] * b[5] < 0.05
assert cost[0] + 64 > 512 and cost[2] + 64 < 512
# Compare independent trials at m=0.10, simultaneous flips in the bad case.
rng = np.random.default_rng(156)
n = 60000
approved = rng.binomial(64, 0.10, (n, 7)) <= cut
counts = np.zeros_like(approved, dtype=int)
done = np.zeros_like(approved)
stop = np.full(n, 512)
for t, c in enumerate(cuts, 1):
    latent = rng.binomial(64, [0.11] + [0.05] * 6, counts.shape)
    counts += latent - rng.binomial(latent, 0.10)
    done |= counts <= c
    stop[done[:, 1:].all(1)] = np.minimum(stop[done[:, 1:].all(1)], 64 * t)
stop = stop[approved[:, 1:].all(1)] + 64
mc = np.array(
    [
        (approved[:, 0] & done[:, 0]).mean(),
        (approved[:, 1:] & done[:, 1:]).all(1).mean(),
        stop.mean(),
        stop.std(),
    ]
)
tail = 1 - f[2, :-1]
sd = 64 * np.sqrt(tail @ (2 * np.arange(8) + 1) - tail.sum() ** 2)
print("m=.10 sd and MC bad,good,total,sd", sd, mc)
assert np.all(
    abs(mc - [ok[2] * b[2], ok[2] ** 6 * f[2, -1], cost[2] + 64, sd])
    < [0.002, 0.005, 2, 2]
)
