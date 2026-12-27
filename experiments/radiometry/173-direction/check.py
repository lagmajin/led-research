from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../145-disk/audit").reshape(-1, 3, 42)
ex = read("../152-angular/extra")
t = read("../146-limb/timing")
keys = np.vstack([a[:, 0, :2], ex[:, :2]])
Y = np.r_[
    a[:, 1, 3],
    [t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 5].item() for d, h in ex[:, :2]],
]
D = np.r_[a[:, 0, 16], ex[:, 15]]
K = read("../172-response/fine")[:, :5]
ref = read("../171-yaw/direct").reshape(-1, 6, 7)[:, 0]
b = np.stack(
    [
        read("../172-response/" + k).reshape(-1, 2, 16)[:, :, 3:8]
        for k in ["background", "repeat"]
    ]
)
bg = b[:, :, 0] + D[None, :, None] * (b[:, :, 1] - b[:, :, 0]) / 50000
w = read("minutes")
assert np.allclose(w[:, :2], keys)
theta = np.degrees(np.arccos(-w[:, 3]))
sky, sun = w[:, 5:].reshape(-1, 7, 2).T
print(np.max(abs(sun[3] - D)), w.shape)
day = keys[:, 0]
strong = D >= 10000
full = strong & (ref[:, 1] == 1)
g = (Y - bg[:, :, 0]) / np.maximum(K[:, 0] * D, 1)
v = np.ptp(sun[2:5], axis=0) / np.maximum(1, sun[2:5].max(0))
np.set_printoptions(precision=3, suppress=True)

assert np.allclose(sun[3], D) and np.all(sky[3] > 0)
lo = (Y - bg[:, :, 0].max(0)) / np.maximum(D * K[:, 0], 1)
hi = (Y - bg[:, :, 4].min(0)) / np.maximum(D * K[:, 0], 1)
i, j = np.where(
    full[:, None] & full & (day[:, None] != day) & (abs(theta[:, None] - theta) <= 0.5)
)
bound = np.tan(np.radians(np.maximum(theta[i], theta[j]) + 0.266)) * np.radians(
    abs(theta[i] - theta[j]) + 0.532
)
gap = lo[i] - hi[j] - bound
print(len(i) // 2, sum(gap > 0))
print(np.c_[i, j, theta[i], theta[j], lo[i], hi[j], bound, gap][gap > 0][:6])
for mask in [full & (v <= 0.2), full & (v > 0.2)]:
    print(mask.sum(), np.percentile(g.mean(0)[mask], [0, 50, 100]))
base = b.mean(0)[:, 0]
slope = K + (b.mean(0)[:, 1] - base) / 50000
pred = np.stack(
    [base * (sky[k] / sky[3])[:, None] + slope * sun[k, :, None] for k in (3, 2, 4)]
)

grid = np.stack(
    [pred[0]]
    + [
        pred[0] + q * (pred[k] - pred[0])
        for k in [1, 2]
        for q in np.arange(0.25, 1.01, 0.25)
    ]
)
err = abs(grid - Y[None, :, None])
out = np.empty((len(Y), 4))
for d in np.unique(day):
    test = day == d
    loss = err[:, ~test].mean(1)
    u, r = np.unravel_index(loss.argmin(), loss.shape)
    out[test] = np.c_[
        err[0, test, 0],
        err[0, test, loss[0].argmin()],
        err[loss[:, 0].argmin(), test, 0],
        err[u, test, r],
    ]
out = np.c_[out, np.where(strong, out[:, 3], out[:, 0])]
for mask in [day > 0, strong, ~strong, full & (v <= 0.2), full & (v > 0.2)]:
    print(mask.sum(), out[mask].mean(0), out[mask].max(0))
print(sum(out[day == d].mean(0) < out[day == d, 0].mean() for d in np.unique(day)))
assert len(i) == 64 and sum(gap > 0) == 20
assert np.all(hi[full] >= lo[full]) and np.allclose(
    pred[0], bg.mean(0) + K * D[:, None]
)
assert out[:, 4].mean() < out[:, 3].mean() < out[:, 1].mean()
assert out[~strong, 4].mean() == out[~strong, 0].mean()
print(
    "days worse",
    [
        (int(d), round(float(out[day == d, 4].mean() - out[day == d, 0].mean())))
        for d in np.unique(day)
        if out[day == d, 4].mean() > out[day == d, 0].mean()
    ],
)
