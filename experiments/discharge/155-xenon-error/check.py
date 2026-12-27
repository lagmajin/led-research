"""Sequential xenon calibration when a timing readout misses reversals."""
import numpy as np

# Conservative truncation of experiment 154's 0.1081754932538401.
q0 = 0.1081754932
limit = 0.2
alpha = 0.05
stride = 64
N = 512


def walk(rate, cuts=None):
    """Return first-passage thresholds and cumulative pass probabilities."""
    v = np.ones(1)
    spent = 0.0
    out, cdf = [], []
    for n in range(1, N + 1):
        v = np.convolve(v, [1 - rate, rate])
        if n % stride:
            continue
        if cuts is None:
            budget = alpha * n / N - spent
            c = int(np.searchsorted(v.cumsum(), budget, side="right")) - 1
        else:
            c = cuts[n // stride - 1]
        spent += v[: c + 1].sum()
        v[: c + 1] = 0
        assert abs(v.sum() + spent - 1) < 1e-12
        if cuts is None:
            assert spent <= alpha * n / N + 1e-12
        out.append(c)
        cdf.append(spent)
    return out, np.array(cdf)


def summary(cuts, miss):
    bad = walk(0.11 * (1 - miss), cuts)[1][-1]
    good = walk(0.05 * (1 - miss), cuts)[1] ** 6
    tail = np.r_[1.0, 1 - good[:-1]]
    mean = stride * tail.sum()
    sd = stride * np.sqrt(tail @ (2 * np.arange(tail.size) + 1) - tail.sum() ** 2)
    return np.array([bad, good[-1], mean, sd, 100 * (1 - mean / N)])


old = walk(q0)[0]
safe, bound = walk(q0 * (1 - limit))
assert old == [1, 5, 11, 16, 22, 29, 35, 41]
print("cuts, boundary", safe, bound[-1])
print("miss, naive bad, safe bad, safe good, mean, sd, saved percent")
for miss in (0.0, 0.05, 0.1, 0.2, 0.25):
    row = summary(safe, miss)
    print(miss, *(f"{x:.6f}" for x in [summary(old, miss)[0], *row]))
    if miss <= limit:
        assert row[0] <= bound[-1] <= alpha
    else:
        assert row[0] > alpha
assert summary(old, limit)[0] > alpha
expected = summary(safe, limit)
assert expected[2] < N

# Bad detector: all six latent reversal events and misses coincide.
# Good detector: independent latent events and independent misses per pair.
rng = np.random.default_rng(155)
k = 60000
counts = np.zeros((k, 7), dtype=int)
passed = np.zeros_like(counts, dtype=bool)
stop = np.full(k, N)
for j, cut in enumerate(safe, 1):
    true = rng.binomial(stride, [0.11] + [0.05] * 6, counts.shape)
    counts += true - rng.binomial(true, limit)
    passed |= counts <= cut
    done = passed[:, 1:].all(axis=1)
    stop[done] = np.minimum(stop[done], j * stride)
mc = np.array([passed[:, 0].mean(), done.mean(), stop.mean(), stop.std()])
print("MC", mc)
assert np.all(abs(mc - expected[:4]) < [0.004, 0.005, 2, 2])
