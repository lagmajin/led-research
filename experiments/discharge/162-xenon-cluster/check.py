"""Reference calibration with independent 4-flash blocks, arbitrary dependence within."""

import numpy as np


def cdfs(p, n=512):
    a = np.zeros((n + 1, n + 1))
    a[0, 0] = 1
    for i in range(n):
        a[i + 1] = (1 - p) * a[i]
        a[i + 1, 1:] += p * a[i, :-1]
    assert np.allclose(a.sum(1), 1, atol=2e-13, rtol=0)
    return a.cumsum(1)


def score(p, q):
    a, b = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
    a[::5] = np.diff(cdfs(p, 421)[421], prepend=0)
    b[::4] = np.diff(cdfs(q, 91)[91], prepend=0)
    return np.convolve(a, b)[:170].sum()


R, G = cdfs(0.15), cdfs(0.05)
good = cdfs(0.1)[64, 12] * score(0.05, 0.0425)
bad = score(0.1081754932 * 0.85, 0.1081754932 * (0.95 - 0.286018))
ordinary = cdfs(0.286018)[64, 12]
assert max(bad, ordinary) < 0.05
print("ordinary and main", ordinary, bad)
# First 39 independent blocks of four, then one of two.
broken = 0.85 * R[39, 4] + 0.15 * R[39, 3]
print("161 clustered reference calibration pass", broken)
# Counterexample needs r>.15 to exceed 5% for the joint decision.
joint = min(
    0.80 * cdfs(0.20)[39, 4] + 0.20 * cdfs(0.20)[39, 3],
    cdfs(0.27)[64, 12],
    score(0.11 * 0.8, 0.11 * 0.68),
)
print("161 clustered joint false pass", joint)
assert joint > 0.05


# Count independent blocks once each, or certify the sum by a convex majorant.
# In block-equivalent units, t is the allowed sum, possibly a multiple of 1/4.
def major(cdf, t):
    j = np.arange(len(cdf))
    return np.min(cdf.cumsum()[j >= t] / (j[j >= t] + 1 - t))


def design(all_four):
    for n in range(1, 513):
        if R[n, 0] > 0.05 - 1e-10:
            continue
        h = np.flatnonzero(R[n, : n + 1] <= 0.05 - 1e-10)[-1]
        if all_four:
            for i in range(4 * h + 3, -1, -1):
                t = i / 4
                risk = major(R[n, : n + 1], t)
                if risk <= 0.05 - 1e-10:
                    break
            power = (
                good * (1 - major(1 - np.r_[G[n, n - 1 :: -1], 0], n - t - 0.25))
            ) ** 6
        else:
            t, risk = h, R[n, h]
            power = (good * G[n, h]) ** 6
        if power >= 0.8:
            return n, t, risk, power


print("mode blocks threshold risk power refs flashes")
for mode in (False, True):
    n, t, risk, power = design(mode)
    print(mode, n, t, risk, power, 421 + n * (1 + 3 * mode), 512 + 4 * n)
    assert n == (208 if mode else 158) and risk < 0.05 and power >= 0.8
# Each block has either a miss in slot 4 only, or none.
# Sample one slot uniformly, independently across blocks.
rng = np.random.default_rng(162)
n = 158
count = 0
for _ in range(100):
    active = rng.random((1000, n)) < 0.6
    selected = rng.integers(4, size=(1000, n))
    count += np.count_nonzero((active & (selected == 3)).sum(1) <= 16)
sd = np.sqrt(R[n, 16] * (1 - R[n, 16]) / 100000)
print("first only, random, expected, sd", 1, count / 100000, R[n, 16], sd)
assert abs(count / 100000 - R[n, 16]) < 5 * sd
