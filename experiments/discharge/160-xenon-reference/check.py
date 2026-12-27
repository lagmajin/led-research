"""Imperfect xenon reference. Marginal binomial bounds with inter-stage dependence."""

import numpy as np


def table(p):
    a = np.zeros((513, 513))
    a[0, 0] = 1
    for i in range(512):
        a[i + 1] = (1 - p) * a[i]
        a[i + 1, 1:] += p * a[i, :-1]
    assert np.allclose(a.sum(1), 1, atol=1e-12, rtol=0)
    return a


def cal(m):
    return table(m)[64, :13].sum()


def total(a, b, k, w):
    wr, wo = w
    ref = np.zeros(k * wr + 1)
    ref[::wr] = a[k, : k + 1]
    plain = np.zeros((512 - k) * wo + 1)
    plain[::wo] = b[512 - k, : 513 - k]
    return np.convolve(ref, plain).cumsum()


q0 = 0.1081754932
u = 0.286018
assert cal(u) < 0.05 < cal(u - 1e-6)
bad_r = table(q0 * 0.85)
bad_o = table(q0 * (0.95 - u))
good_r = table(0.05)
good_o = table(0.05 * 0.85)
C = cal(0.1)
print("calibration", cal(u), C)
print("weight k cut upper at u overall good")
first = []
for w in [(1, 1), (6, 5), (5, 4), (4, 3), (2, 1)]:
    passed = []
    for k in range(513):
        bad = total(bad_r, bad_o, k, w)
        cut = np.flatnonzero(bad <= 0.05 - 1e-10)[-1]
        good = (C * total(good_r, good_o, k, w)[cut]) ** 6
        if good >= 0.80:
            passed.append(k)
        if k in (256, 384, 512) or passed == [k]:
            print(w, k, cut, round(bad[cut], 8), round(good, 8))
        if k == 384 and w == (1, 1):
            print(
                "legacy worst",
                min(cal(0.20), total(table(0.11 * 0.85), table(0.11 * 0.75), k, w)[39]),
            )
    first.append(passed[0])
assert first == [397, 398, 394, 398, 421]
k, w, cut = 394, (5, 4), 165
bound = total(bad_r, bad_o, k, w)[cut]
assert bound < 0.05
legacy = min(cal(0.20), total(table(0.11 * 0.85), table(0.11 * 0.75), 384, (1, 1))[39])
assert legacy > 0.14
broken = min(cal(0.27), total(table(0.11 * 0.8), table(0.11 * 0.68), k, w)[cut])
print("miss .20 q=.11 m=.27", broken)
assert broken > 0.05
P = (C * total(good_r, good_o, k, w)[cut]) ** 6
rng = np.random.default_rng(160)
shape = (100000, 6)
score = 5 * rng.binomial(k, 0.05, shape) + 4 * rng.binomial(512 - k, 0.0425, shape)
mc = (
    (score.max(axis=1) <= cut) & (rng.binomial(64, 0.1, shape).max(axis=1) <= 12)
).mean()
se = np.sqrt(P * (1 - P) / shape[0])
print("good MC, SD", mc, se)
assert abs(mc - P) < 5 * se
print(
    "savings vs full and vs equal",
    512 - k,
    100 * (512 - k) / 512,
    397 - k,
    100 * (397 - k) / 397,
)
