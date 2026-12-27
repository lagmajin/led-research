from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
fresh = read("../199-seats/background").reshape(-1, 3, 2, 6)
hits = read("../203-footprint/hits").reshape(-1, 2, 2, 9)
t = read("../146-limb/timing")
sel = hits[:, 0, 0, 0].astype(int)
days = a[:, 0, 0]
Y = np.array(
    [
        t[(t[:, 0] == day) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for day, h in a[:, 0, :2]
    ]
)

D = []
B = []
K = []
for key in ["0", "1", "2", "50"]:
    prefix = "../205-depth/" if key == "50" else ""
    direct = read(prefix + "d" + key).reshape(-1, 3, 7)
    base = read(prefix + "b" + key).reshape(-1, 2, 8)
    assert np.allclose(a[:, :, :3], direct[:, :, :3])
    assert np.allclose(base[:, :, :5], b[:, :, :5])
    K.append(direct[:, :, 4:6])
    D.append(direct[:, :, 3] * base[:, 0, 4, None])
    B.append(base[:, :, 5:])
assert np.allclose(K[0], 1)
assert np.allclose(K[1] * K[2], K[3])
assert np.all(K[1] <= 1) and np.all(K[2] >= 1)
D = np.array(D)
B = np.array(B)
P = D[:, :, None, :] + B
E = P.mean(2)
err = abs(E - Y)
np.set_printoptions(precision=3, suppress=True)
print(
    "old discrepancy",
    abs(D[0] - a[:, :, 3] * b[:, 0, 4, None]).max(),
    abs(B[0] - b[:, :, 5:]).max(),
)
stable = np.isin(np.arange(len(days)), sel)[:, None] & (np.arange(3) < 2)
dark = D[0] == 0


def cross(x):
    return x[3] - x[1] - x[2] + x[0]


for arr in [D, B, B.mean(2), E]:
    z = cross(arr)
    print("cross", abs(z).mean(), np.percentile(abs(z), 95), z.min(), z.max())
p1 = (err[1] - err[0] + err[3] - err[2]) / 2
p2 = (err[2] - err[0] + err[3] - err[1]) / 2
assert np.allclose(p1 + p2, err[3] - err[0])
for mask in [stable, ~dark, dark, D[0] >= 0]:
    print(
        mask.sum(),
        err[:, mask].mean(1),
        err[:, mask].max(1),
        p1[mask].mean(),
        p2[mask].mean(),
    )
    for j in [0, 1]:
        print(abs(P[:, :, j] - Y)[:, mask].mean(1))
for j in range(3):
    v = dark[:, j]
    print("seat", j + 1, err[:, v, j].mean(1), p1[v, j].mean(), p2[v, j].mean())
for d in np.unique(days):
    print(int(d), err[:, days == d].mean((1, 2)))
print("calls", P.shape[1] * P.shape[2] * P.shape[3])
assert np.allclose(read("spectrum"), read("../205-depth/spectrum"))
assert np.max(abs(cross(D))) < 1e-8 and np.max(abs(cross(E))) < 3
assert np.all(err[1:3, dark].mean(1) > err[0, dark].mean())
assert p1[dark].mean() < 0 < p2[dark].mean()
assert abs(B[0] - b[:, :, 5:]).max() < 0.1
assert abs(D[0] - a[:, :, 3] * b[:, 0, 4, None]).max() < 0.002
approx = E[1] + E[2] - E[0]
print("approx", abs(approx - Y).mean(), abs(approx - Y)[dark].mean())
print(
    "interaction MAE",
    cross(err)[dark].mean(),
    "sign crossings",
    np.sum(((E - Y).min(0) < 0) & ((E - Y).max(0) > 0) & dark),
)
print(
    "days improved",
    np.sum(
        [err[3, days == d].mean() < err[0, days == d].mean() for d in np.unique(days)]
    ),
)
