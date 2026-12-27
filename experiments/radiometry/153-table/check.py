"""Black, half reflectance and nominal tabletop, matched seeds."""

from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


a = read("ablation").reshape(3, -1, 2, 2, 8)
key = a[0, :, 0, 0, :2]
assert np.all(a[..., :2] == key[None, :, None, None, :])
assert np.all(a[..., 2] == np.array([0, 0.5, 1])[:, None, None, None])
assert np.all(a[..., 3] == np.array([0, 50000])[:, None])
assert np.all(a[..., 4] == [142, 153])
v = read("../152-angular/vectors")
extra = read("../152-angular/extra")
v = np.vstack([v, extra[:, :15]])
idx = np.array([np.flatnonzero((v[:, :2] == x).all(1)).item() for x in key])
assert np.all(v[idx][:, [5, 9]] == 1)
D = np.r_[read("../145-disk/audit")[::3, 16], extra[:, 15]][idx]
ref = read("../146-limb/timing")
Y = np.array(
    [
        ref[(ref[:, 0] == day) & (ref[:, 1] == round(h * 60)), 4:7].reshape(3)
        for day, h in key
    ]
)
S = a[:, :, 0, :, 5:]
F = a[:, :, 1, :, 5:]
K = np.c_[-v[idx, 6], -v[idx, 11], np.zeros(len(idx))]
direct = K * D[:, None]
diffuse = (F - S) * D[None, :, None, None] / 50000
E = S + diffuse + direct[None, :, None, :]
avg = E.mean(2)
loss = avg[2] - avg[0]
gap = (avg[0] + avg[2]) * 0.5 - avg[1]
nom = np.vstack(
    [read("../147-photo/width_indirect").reshape(-1, 3, 2)[:, :, 0], extra[:, 16:19]]
)[idx]
print("max sky replay error", abs(nom - S[2, :, 0]).max())
print(
    "half linear bias mean/min/max, max seed spread",
    gap.mean(),
    gap.min(),
    gap.max(),
    abs(E[:, :, 0] - E[:, :, 1]).max(),
)
np.set_printoptions(precision=3, suppress=True)
for group in [key[:, 0] == 17, key[:, 0] != 17, np.ones(len(idx), bool)]:
    print("n", sum(group), "mean loss sky, sun, total, MAE nominal half black")
    print(
        np.c_[
            (S[2] - S[0])[group].mean((0, 1)),
            (diffuse[2] - diffuse[0])[group].mean((0, 1)),
            loss[group].mean(0),
            abs(avg[::-1, group] - Y[group]).mean(1).T,
        ]
    )
    print(
        "seat2 gross direct alone > obs, black > obs",
        sum(direct[group, 1] > Y[group, 1]),
        sum(avg[0, group, 1] > Y[group, 1]),
    )
m = key[:, 0] == 17
print("17 h, obs2, direct, black, half, nominal, loss, gap")
print(np.c_[key[m, 1], Y[m, 1], direct[m, 1], avg[:, m, 1].T, loss[m, 1], gap[m, 1]])
print(
    "max seed diff of lost light", abs((E[2] - E[0])[:, 0] - (E[2] - E[0])[:, 1]).max()
)

probe = read("probe").reshape(2, -1, 2, 2, 8)
assert np.all(probe[..., :2] == a[:1, ..., :2]) and np.all(
    probe[..., 3:5] == a[:1, ..., 3:5]
)
assert np.all(probe[..., 2] == np.array([0.25, 0.75])[:, None, None, None])
A = probe[:, :, 0, :, 5:]
P = (
    A
    + (probe[:, :, 1, :, 5:] - A) * D[None, :, None, None] / 50000
    + direct[None, :, None, :]
)
q = np.array([0.25, 0.75])[:, None, None, None]
linear = E[:1] + q * (E[2:] - E[:1])
quad = linear - 4 * q * (1 - q) * ((E[:1] + E[2:]) / 2 - E[1:2])
for value in [linear, quad]:
    diff = value - P
    print(
        "mean abs p95 max by seed, max averaged",
        np.quantile(abs(diff), [0.95, 1]),
        abs(diff).mean(),
        abs(diff.mean(2)).max(),
    )
print("min black minus measured 17", np.min(E[0, m, :, 1] - Y[m, 1, None]))
print(
    "seed spread of gap",
    abs(((E[0] + E[2]) / 2 - E[1])[:, 0] - ((E[0] + E[2]) / 2 - E[1])[:, 1]).max(),
)
assert len(idx) == 41 and m.sum() == 11
assert np.max(abs(nom - S[2, :, 0])) < 0.1
assert np.all(E[0, m, :, 1] > Y[m, 1, None])
assert np.all(direct[m & (key[:, 1] <= 16.5), 1] > Y[m & (key[:, 1] <= 16.5), 1])
assert np.all(loss > 0) and np.all(gap[m, 1] > 0)
assert abs(quad - P).mean() < abs(linear - P).mean()
