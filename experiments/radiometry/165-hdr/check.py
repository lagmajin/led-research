from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


r = read("../164-mix/regions").reshape(4, 3, 25)
a = read("../145-disk/audit").reshape(-1, 3, 42)
idx = [
    np.flatnonzero((a[:, 0, 0] == d) & (a[:, 0, 1] == t / 10)).item()
    for d, t in r[:, 0, :2]
]
m = read("../160-glass/meter").reshape(4, 4, 2, 2, 8)[2]
assert np.all(m[:, :, :, :2] == r[:, 0, None, None, :2])
assert np.all(m[:, :, :, 3] == np.array([0, 50000])[:, None])
S, F = m[:, :, :, 5:].mean(2).transpose(1, 0, 2)
K = read("../147-photo/width").reshape(-1, 3)[idx]
A = a[idx, 0, 9:11]
B = a[idx, 0, 16:18]
Y = a[idx, :, 3]
E = (
    S[:, None, :] * (A / A[:, :1])[:, :, None]
    + B[:, :, None] * (K + (F - S) / 50000)[:, None, :]
)
np.set_printoptions(precision=4, suppress=True)


x = read("means").reshape(4, 3, 2, 2)
z = read("shift").reshape(4, 1089, 5)
assert np.all(z[:, :, 0] == r[:, 0, None, 0]) and np.all(z[:, :, 1:] > 0)
assert np.allclose(z[:, 544, 1:], x[:, 0].reshape(4, 4))
v = z[:, :, 1::2] / z[:, :, 2::2]
R = x[:, :, :, 0] / x[:, :, :, 1]
print("HDR current next min max")
print(np.concatenate([R, v.min(1)[:, None], v.max(1)[:, None]], axis=1))
print("11 seat1 current,next,target", E[-1, :, 0], Y[-1, 0])
q = (E[-1, 0, 0] - 1.2 * Y[-1, 0]) / (E[-1, 0, 0] - E[-1, 1, 0])
assert 0 < q < 1 and np.all(R[-1, 1] > R[-1, 2])
mix = (1 - q) * x[-1, 1] + q * x[-1, 2]
limit = mix[:, 0] / mix[:, 1]
print(
    "weight, ceiling, nominal deficit %, worst shift deficit %",
    q,
    limit,
    100 * (1 - limit / R[-1, 0]),
    100 * (1 - limit / v[-1].min(0)),
)
print(
    "lower bound all independent box shifts",
    z[-1, :, 1::2].min(0) / z[-1, :, 2::2].max(0),
)
print("JPEG G", r[:, 0, 4:8:2] / r[:, 0, 5:9:2])
gain = (R[0, 0, 0] - 1) / (R[0, 1, 0] - 1)
pred = 1 + gain * (R[:, 1] - 1)
print("day9 upper contrast gain", gain)
for a0 in [R[:, 1], pred]:
    err = np.abs(np.log2(a0[1:] / R[1:, 0]))
    print("abs EV,mean,max", err, err.mean(), err.max())
print("adjusted ceiling", 1 + gain * (limit - 1))
low = z[:, :, 1::2].min(1) / z[:, :, 2::2].max(1)
high = z[:, :, 1::2].max(1) / z[:, :, 2::2].min(1)
assert np.all(1 + gain * (limit - 1) < low[-1])
assert np.allclose(v[:, 544], R[:, 0])
assert np.all(low[-1] > limit)
need = (low[-1] - 1) / (limit - 1)
allow = (high[0] - 1) / (R[0, 1:].min(0) - 1)
print("gain min 11, max 9", need, allow)
print("9 seat1 measured, current, next", Y[0, 0], E[0, :, 0])
wh = np.array([[117, 71], [140, 40], [117, 70], [140, 40]])
print(
    "direct pixels, summed-area inputs, lookups",
    1089 * wh.prod(1).sum(),
    (wh + 32).prod(1).sum(),
    1089 * 16,
)
assert need[1] > allow[1] and np.all(abs(E[0, :, 0] / Y[0, 0] - 1) < 0.2)
