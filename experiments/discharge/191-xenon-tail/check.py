"""Pair smoothing for independent xenon detection counts."""

import numpy as np

rng = np.random.default_rng(191)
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


print("J j old_k bin_k cap used_k gain cdf_k cdf_next")
for J, j, old in [
    (0, 12, 161331),
    (0.001, 8, 161195),
    (0.002, 8, 161083),
    (0.004, 8, 160859),
    (0.006, 8, 160635),
    (0.020, 8, 159056),
]:
    pair = np.array([groups(j, J, 0), groups(j, 0, J)])
    q = pair.mean(axis=1).min()
    cap = int(pair.min() * (n - 1))
    for a in rng.uniform(0, J, 100):
        g = groups(j, a, J - a)
        assert g.min() >= pair.min() and g.mean() >= q - 1e-14
    F = cdf(q)
    k = np.searchsorted(F, beta) - 1
    assert F[k] < beta < F[k + 1]
    used = max(old, min(k, cap))
    print(f"{J:.3f} {j} {old} {k} {cap} {used} {used - old} {F[k]:.9f} {F[k + 1]:.9f}")
    if J <= 0.004:
        assert used > old
    if J == 0.020:
        assert cap < old


# Explicit counterexample outside the sufficient interval
def exact(p):
    m = np.ones(1)
    for x in p:
        m = np.convolve(m, [1 - x, x])
    return m.cumsum()


p = np.array([0.1, 0.9, 0.2])
print("counterexample k=1", exact(p)[1], exact([0.5, 0.5, 0.2])[1])
assert exact(p)[1] > exact([0.5, 0.5, 0.2])[1]
