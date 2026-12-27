"""Matched finite angular source and isotropic-field check."""

import numpy as np
from pathlib import Path


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


r = read("rim").reshape(5, -1, 2, 2, 6)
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
K = read("direct").T
assert np.allclose(K[0], -v[:, 11], atol=1e-12, rtol=0)
h = np.arange(5) / 8
# Independently integrate the overlap under the cosine-weighted hemisphere.
mu = (np.arange(100000) + 0.5) / 100000


def overlap(c):
    x = np.minimum(1, h[:, None] * np.sqrt(1 - c * c) / (2 * c))
    return 2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x * x))


iso = (overlap(mu) * 2 * mu).mean(1)
sky = read("sky")
gpu = sky / sky[0]
F = r[:, :, 1, :, 5]
S = r[:, :, 0, :, 5]
bg = S + (F - S) * D[None, :, None] / 50000
dire = K * D
E = bg.mean(2) + dire
only = bg[0].mean(1) + dire
naive = bg[0].mean(1) * iso[:, None] + dire
point = overlap(-v[:, 3]) * dire[0]
train = (v[:, 0] == 17) & (v[:, 1] <= 16.5)
late = v[:, 1] > 16.5
other = np.isin(v[:, 0], [4, 5, 6, 7, 8, 12])
test = ~(train | late | other)


def mae(x, m):
    return np.abs(x[:, m] - Y[m]).mean(1)


np.set_printoptions(precision=4, suppress=True)
print("mm isotropic quadrature GPU1 GPU2", np.c_[h * 8, iso, gpu])
print("max iso discrepancy", abs(iso[:, None] - gpu).max())
print(
    "center direct abs mean max lx", abs(point - dire).mean(), abs(point - dire).max()
)
for m in [train, test, late, other]:
    print(
        "n MAE all, direct only, iso background",
        m.sum(),
        np.c_[mae(E, m), mae(only, m), mae(naive, m)],
    )
j = mae(E, train).argmin()
print("selected", j, "seed max diff", abs(bg[j, :, 0] - bg[j, :, 1]).max())
print("mean loss sky reflected direct")
for m in [train, test, late, other]:
    print(
        np.array(
            [
                (S[0] - S[j])[m].mean(),
                (bg[0] - bg[j] - S[0] + S[j])[m].mean(),
                (dire[0] - dire[j])[m].mean(),
            ]
        )
    )
print("17 measured, bare, rim, direct only", np.c_[Y, E[0], E[j], only[j]][train])

assert np.all(np.isfinite(E)) and np.all(np.diff(K, axis=0) <= 0)
assert np.max(abs(iso[:, None] - gpu)) < 0.001
assert abs(point - dire).max() < 0.051
assert j == 2 and mae(only, train).argmin() == 3
assert mae(E, test)[j] < mae(E, test)[0] and mae(E, other)[j] > mae(E, other)[0]
assert np.array_equal(
    [train.sum(), test.sum(), late.sum(), other.sum()], [7, 29, 16, 31]
)
for seed in range(2):
    single = bg[:, :, seed] + dire
    assert mae(single, train).argmin() == j
    assert mae(single, other)[j] > mae(single, other)[0]
print("weak-day MAE baseline and selected")
for d in sorted(set(v[other, 0])):
    print(int(d), mae(E, v[:, 0] == d)[[0, j]])
print("worst background substitution error", abs(naive[j] - E[j]).max())
