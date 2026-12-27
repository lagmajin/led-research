"""Independent pairs, observing only equality of two successive xenon states."""

import numpy as np

rng = np.random.default_rng(171)
p = np.array([0.60, 0.21])
u = np.array([0.64, 0.25])
alpha = 0.00083 / 2


def agree(persist, rate):
    return 1 - 2 * rate * (1 - rate) * (1 - persist)


def cdf(n, q):
    k = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log((n - k + 1) / k * q / (1 - q)))]
    mass = np.exp(logs - logs.max())
    return np.cumsum(mass / mass.sum())


def certify(n, actual, boundary):
    f = cdf(n, boundary)
    k = np.flatnonzero(f <= alpha)[-1]
    assert f[k] <= alpha < f[k + 1]
    return k, cdf(n, actual)[k]


q = agree(p, 0.05)
other = 1 - (1 - q) / (2 * 0.15 * 0.85)
assert np.allclose(agree(other, 0.15), q) and np.all(other > u)
print("same observations, alternate p", q, other)
print("r n cutoffs joint lower cost net lower for 6 pairs")
for rate in [None, 0.15, 0.05]:
    actual, bound = (p, u) if rate is None else (agree(p, rate), agree(u, rate))
    for n in 4096 * 2 ** np.arange(8):
        result = [certify(n, x, y) for x, y in zip(actual, bound)]
        # Union bound: independence between the two tests is not required.
        lower = max(0, sum(a[1] for a in result) - 1)
        cost = 16 * n
        net = 6 * (519244 - 10668) * lower - cost
        if n == 4096 or lower >= 0.95:
            print(rate, n, [int(a[0]) for a in result], lower, cost, net)
        if lower >= 0.95:
            break
    assert lower >= 0.95 and net > 0
    assert n == {None: 4096, 0.15: 65536, 0.05: 131072}[rate]
    if rate is not None:
        for j in range(2):
            before = rng.random(200000) < rate
            after = np.where(
                rng.random(before.size) < p[j], before, rng.random(before.size) < rate
            )
            assert abs((before == after).mean() - actual[j]) < 0.003
