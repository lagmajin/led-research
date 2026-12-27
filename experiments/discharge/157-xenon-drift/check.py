"""Bounded drift between reference pulses and normal flashes, NumPy only."""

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
B = passage(q0 * (1 - grid))[:, -1]
bad = passage(0.11 * (1 - grid))[:, -1]
assert np.all(np.diff(B) >= -1e-13) and np.all(np.diff(cal, axis=0) <= 1e-13)


def limits(delta):
    up = np.minimum(np.arange(1, len(grid)) + delta, len(grid) - 1)
    upper = (cal[:-1] * B[up, None]).max(0)
    j = np.flatnonzero(upper <= 0.05)[-1]
    return j, upper


print("delta cut upper upper_15 attainable_bad_15 worst_m good_m10")
for step in [0, 5, 10, 20, 40, 60, 100, 200]:
    j, ub = limits(step)
    shifted = np.minimum(np.arange(len(grid)) + step, len(grid) - 1)
    prob = cal[:, 15] * bad[shifted]
    i = np.argmax(prob)
    good = (
        cal[200, j] * passage(np.array([0.05 * (1 - grid[200 + step])]))[0, -1]
    ) ** 6
    print(
        f"{grid[step]:.4f} {j} {ub[j]:.8f} {ub[15]:.8f} {prob[i]:.8f} {grid[i]:.4f} {good:.8f}"
    )
    if step == 100:
        c = j
        m = grid[i]
        shifted_bad = bad[shifted[i]]
        target = cal[i, [15, c]] * shifted_bad
        print("same bad specimen m, m + delta, old/new", m, grid[shifted[i]], target)
        assert target[0] > 0.05 and target[1] < 0.05
        assert ub[j] <= 0.05
        # Monte Carlo on identical pairs. All six flip together and their misses coincide.
        rng = np.random.default_rng(157)
        n = 100000
        misses = rng.binomial(64, m, n)
        cumulative = np.zeros(n, dtype=int)
        accepted = np.zeros(n, dtype=bool)
        for threshold in cuts:
            latent = rng.binomial(64, 0.11, n)
            cumulative += latent - rng.binomial(latent, m + 0.05)
            accepted |= cumulative <= threshold
        estimate = np.array([(accepted & (misses <= k)).mean() for k in [15, c]])
        print("MC", estimate, "SD of mean", np.sqrt(target * (1 - target) / n))
        assert np.all(abs(estimate - target) < 0.004)
for step in range(21):
    if limits(step)[1][15] > 0.05:
        print(
            "last certified delta and next step",
            grid[step - 1],
            grid[step],
            limits(step - 1)[1][15],
            limits(step)[1][15],
        )
        break
assert 0 < step < 20 and c < 15
assert step == 9 and c == 12
print("m=.10 delta=.05 cut good-pass mean total SD total, savings vs 512")
F = passage(np.array([0.05 * (1 - 0.15)]))[0] ** 6
tail = 1 - F[:-1]
total = 64 * (1 + tail.sum())
sd = 64 * np.sqrt(tail @ (2 * np.arange(8) + 1) - tail.sum() ** 2)
for k in [15, c]:
    print(k, cal[200, k] ** 6 * F[-1], total, sd, 100 * (512 - total) / 512)
assert total < 512 and abs(limits(0)[1][15] - 0.04705923) < 1e-8
