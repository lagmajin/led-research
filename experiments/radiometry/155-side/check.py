"""Window-side plate versus symmetric rim."""

import numpy as np
from pathlib import Path


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


r = read("../154-rim/rim").reshape(5, -1, 2, 2, 6)
a = read("../152-angular/vectors")
ex = read("../152-angular/extra")
v = np.vstack([a, ex[:, :15]])
mask = (v[:, 5] == 1) & (v[:, 9] == 1)
D = np.r_[read("../145-disk/audit")[::3, 16], ex[:, 15]][mask]
v = v[mask]
assert np.all(r[..., :2] == v[None, :, None, None, :2])
assert np.all(r[..., 2] == np.arange(5)[:, None, None, None])
assert np.all(r[..., 3] == np.array([0, 50000])[:, None])
assert np.all(r[..., 4] == [142, 154])
ref = read("../146-limb/timing")
Y = np.array(
    [
        ref[(ref[:, 0] == d) & (ref[:, 1] == round(h * 60)), 5].item()
        for d, h in v[:, :2]
    ]
)

mm = np.array([-2, -3, -4, -5, -6, 4])
b = read("side").reshape(6, len(v), 2, 2, 6)
assert np.all(b[..., 2] == mm[:, None, None, None])
assert np.all(b[..., [0, 1, 3, 4]] == r[:1, ..., [0, 1, 3, 4]])
K = read("direct").T
base = -v[:, 11]
assert np.allclose(K[-1], base, atol=1e-12, rtol=0)
t = np.clip(1 - np.maximum(0, mm[:, None] * v[:, 2]) / (-8 * v[:, 3]), -1, 1)
A = 1 - (np.arccos(t) - t * np.sqrt(1 - t * t)) / np.pi
gpu = read("visible")
print("analytical vs ray visibility mean max", abs(A - gpu).mean(), abs(A - gpu).max())
print(
    "center approximation lx mean max",
    abs((A * base - K) * D).mean(),
    abs((A * base - K) * D).max(),
)
K = np.vstack([base, read("../154-rim/direct")[:, 2], K])
r = np.concatenate([r[[0, 2]], b])
F = r[:, :, 1, :, 5]
S = r[:, :, 0, :, 5]
bg = S + (F - S) * D[None, :, None] / 50000
dire = K * D
E = bg.mean(2) + dire
only = bg[0].mean(1) + dire
train = (v[:, 0] == 17) & (v[:, 1] <= 16.5)
late = v[:, 1] > 16.5
other = np.isin(v[:, 0], [4, 5, 6, 7, 8, 12])
test = ~(train | late | other)


def mae(x, m):
    return np.abs(x[:, m] - Y[m]).mean(1)


np.set_printoptions(precision=3, suppress=True)
groups = [train, test, late, other]
j = 2 + np.argmin(mae(E, train)[2:-1])
print("selected", mm[j - 2])
print("MAE train test late weak; mean background loss train weak")
print(
    np.c_[
        *[mae(E, x) for x in groups],
        *[np.mean(bg[:1, x] - bg[:, x], axis=(1, 2)) for x in (train, other)],
    ]
)
print("mean sky, solar bounce, direct reduction")
for x in groups:
    print(
        x.sum(),
        np.array(
            [
                (S[0] - S[j])[x].mean(),
                (bg[0] - bg[j] - S[0] + S[j])[x].mean(),
                (dire[0] - dire[j])[x].mean(),
            ]
        ),
    )
print("seed gap max", abs(bg[j, :, 0] - bg[j, :, 1]).max())
for d in sorted(set(v[:, 0])):
    x = v[:, 0] == d
    print(int(d), x.sum(), mae(E, x)[[0, 1, j, -1]])
print("17th measured base chosen", np.c_[Y, E[0], E[j]][train])
partial = read("partial").reshape(7, 2, 13, 6)
assert np.allclose(partial[:, 0, :, 2], partial[:, 1, :, 2])
assert np.all(partial[:, :, :, 1] == np.array([8192, 32768])[None, :, None])
win, plate, joint = partial[:, 1, :, 3:].transpose(2, 0, 1)
over = win * plate - joint
print(
    "product overstatement mean/max, joint resolution delta",
    over.mean(),
    over.max(),
    abs(partial[:, 0, :, 5] - joint).max(),
)
ii = np.unravel_index(over.argmax(), over.shape)
print("peak day n hour w p joint product", partial[ii[0], 1, ii[1]], (win * plate)[ii])
assert np.all(joint <= np.minimum(win, plate)) and over.max() > 0.04
assert abs(A - gpu).max() < 0.003 and abs((A * base - K[2:]) * D).max() < 0.5
assert mm[j - 2] == -4 and np.allclose(dire[-1], dire[0])
assert np.all(np.diff(K[2:-1], axis=0) <= 0)
for seed in [0, 1]:
    e = bg[:, :, seed] + dire
    assert 2 + mae(e, train)[2:-1].argmin() == j
    assert mae(e, other)[j] > mae(e, other)[0]
assert all(
    mae(E, v[:, 0] == day)[j] > mae(E, v[:, 0] == day)[0] for day in set(v[other, 0])
)
