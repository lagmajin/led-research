"""Live calibration for a changing delay selector, independent synthetic trials."""
import numpy as np

rng = np.random.default_rng(180)
n = 262144
alpha = 0.000415
delta = alpha / 10
k = np.arange(1, n + 1)


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def cdf(p, b):
    u = q(p, b)
    logs = np.r_[0, np.cumsum(np.log((n + 1 - k) / k) + np.log(u / (1 - u)))]
    mass = np.exp(logs - logs.max())
    result = np.cumsum(mass / mass.sum())
    assert abs(mass[1:] @ k / mass.sum() - u * n) < 1e-5
    return result


r = np.sqrt(-np.log(delta) / (2 * 2750000))
old = r + 0.002 * 12 / 32
print("shift margin cutoff bound constant_power ramp_power_MC")
# Fixed calibration rate of 0.5. The ramp is b(t)=0.5+0.002*t.
trials = 200000
ramp = sum(rng.binomial(n // 16, q(0.60, 0.5 + 0.002 * j / 16), trials)
           for j in range(1, 17))
for label, m in [("pre", old + 0.002), ("start", r + 0.002), ("mid", r + 0.001)]:
    tail = cdf(0.64, 0.5 - m)
    t = np.searchsorted(tail, alpha - delta, side="right") - 1
    assert tail[t] <= alpha - delta < tail[t+1]
    power = cdf(0.60, 0.5)[t]
    estimate = np.mean(ramp <= t)
    assert cdf(0.60, 0.502)[t] - 0.004 <= estimate <= power + 0.004
    print(label, f"{m:.9f}", t, f"{tail[t]+delta:.8g}", f"{power:.8g}", estimate)
    if label == "pre":
        worst = t
    if label == "mid":
        assert t > worst and estimate > np.mean(ramp <= worst)
assert abs(old - 0.002104442) < 1e-9
print("binomial draws avoided for worst case", 16 * trials - trials)

u = rng.random((16, 4096))
for p in (0.60, 0.64):
    rate = q(p, 0.5 + 0.002 * np.arange(1, 17)[:, None] / 16)
    assert np.all((u < q(p, 0.5)) <= (u < rate))
    assert np.all((u < rate) <= (u < q(p, 0.502)))
