"""Pair smoothing for independent xenon detection counts."""

import numpy as np

rng = np.random.default_rng(192)
n = 262144
delta = 0.0000415
beta = 0.000415 - delta
r = np.sqrt(-np.log(delta) / (2 * 2750000))
t = (np.arange(16) + 0.5) / 16
L = 0.002 * (0.125 + t)
R = L + 0.001 * (1 - np.exp(-8 * t))


def groups(j, A, B):
    a = 0.05 + 0.9 * (0.5 - r - np.r_[L[:j] + A, R[: 16 - j] + B])
    return 1.64 * a / (1 + 0.64 * a)


def cdf(q):
    x = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log(((n + 1 - x) / x) * (q / (1 - q))))]
    pmf = np.exp(logs - logs.max())
    return np.cumsum(pmf) / pmf.sum()


print("J old_cap new_cap used_191 used_192 gain")
for J, j, old in [
    (0, 12, 161480),
    (0.001, 8, 161344),
    (0.002, 8, 161232),
    (0.004, 8, 161009),
    (0.006, 8, 160723),
    (0.020, 8, 159056),
]:
    pair = np.array([groups(j, J, 0), groups(j, 0, J)])
    q = pair.mean(1).min()
    cap = int(n * q - 2)
    k = np.searchsorted(cdf(q), beta) - 1
    assert k <= cap and k >= old
    print(f"{J:.3f} {int(pair.min() * (n - 1))} {cap} {old} {k} {k - old}")
    if J == 0.020:
        assert k - old == 150


def pmf(p):
    f = np.ones(1)
    for a in p:
        f = np.convolve(f, [1 - a, a])
    return f


for _ in range(1000):
    p = rng.uniform(size=20)
    end = int(p.sum() - 2)
    f = pmf(p)
    assert np.all(np.diff(f[: int(p.sum()) + 1]) >= -1e-14)
    assert np.all(
        f.cumsum()[: end + 1] <= pmf(np.full(20, p.mean())).cumsum()[: end + 1] + 1e-14
    )

p = np.array([0.1, 0.1, 0.99, 0.99])
v = pmf(p).cumsum()[2]
u = pmf(np.full(4, p.mean())).cumsum()[2]
print("outside k=2", v, u)
assert v > u
