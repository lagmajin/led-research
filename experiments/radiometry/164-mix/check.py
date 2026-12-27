from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


r = read("regions").reshape(4, 3, 25)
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


def solve(x):
    ratio = x[:, :, 0] / x[:, :, 1]
    t, u, v = ratio.T
    num = x[:, 1, 1] * (t - u)
    q = np.divide(
        num,
        x[:, 2, 1] * (v - t) + num,
        out=(abs(t - v) < abs(t - u)).astype(float),
        where=(t - u) * (t - v) < 0,
    )
    print("ratio observed current next, clipped weight", np.c_[ratio, q.clip(0, 1)])
    return q.clip(0, 1)


x = np.concatenate([r[:, :1, 4:9], r[:, :2, 9:14]], axis=1)
assert np.all(x > 0)
q = solve(x)
assert np.allclose(q, r[:, 2, 2], atol=1e-5)
hold = solve(x[:, :, 2:4])
assert np.allclose(
    r[:, 2, 9:14], (1 - q[:, None]) * x[:, 1] + q[:, None] * x[:, 2], rtol=1e-5
)
mix = E[:, 0] + q[:, None] * (E[:, 1] - E[:, 0])
P = np.concatenate([E, mix[:, None]], axis=1)
print("11 measured current next mix", np.c_[Y[-1], P[-1].T])
print("other than 9th MAE lux and unused regions RGB")
print(np.c_[abs(P[1:] - Y[1:, None]).mean((0, 2)), r[1:, :, 16:20].mean(0)])
i = -1
lo, hi = np.sort(
    ((Y[i, :, None] * [0.8, 1.2] - E[i, 0, :, None]) / (E[i, 1] - E[i, 0])[:, None])
).T
print("11 meter +/-20% intervals", lo.clip(0), hi.clip(max=1))
t, u, v = x[i, :, :2]
for f in [0.95, 1.05]:
    R = t[0] / t[1] * f
    print(
        "11 ratio factor and weight",
        f,
        np.clip((R * u[1] - u[0]) / ((v[0] - u[0]) - R * (v[1] - u[1])), 0, 1),
    )

assert np.all((x[:3, 0, 0] / x[:3, 0, 1]) > (x[:3, 1:, 0] / x[:3, 1:, 1]).max(1))
assert lo[1] > 1 and 0.95 < lo[0] < 1 and q[i] < hold[i] < 0.4
for j in [0, 2]:
    obs, first, last = x[i, :, j : j + 2]
    z = (1 - lo[0]) * first + lo[0] * last
    ratio = z[0] / z[1]
    target = obs[0] / obs[1]
    print(
        "meter compatible max ratio, observed, deficit %",
        ratio,
        target,
        100 * (1 - ratio / target),
    )
    assert first[0] / first[1] > last[0] / last[1] and ratio < 0.95 * target

print("saturated", r[:, 0, 20:24])
assert not r[-1, 0, 20:24].any()
