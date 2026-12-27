from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


angles = [0]
a = np.stack(
    [
        read(("../190-yaw/" if x != 14 else "") + f"d{x}").reshape(-1, 3, 4)
        for x in angles
    ]
)
b = np.stack(
    [
        read(("../190-yaw/" if x != 14 else "") + f"b{x}").reshape(-1, 2, 8)
        for x in angles
    ]
)
assert np.all(b[:, :, :, 2] == [187, 188])
assert np.all(b[:, :, :, 0] == np.arange(119)[:, None])
assert np.allclose(a[:, :, :, :2], a[0, :, 0:1, :2])
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[0, :, 0, :2]
    ]
)
assert np.isfinite(Y).all()
day = a[0, :, 0, 0]
D = a[:, :, :, 3] * b[:, :, 0, 4, None]
V = a[0, :, :, 2]
E = D[:, :, None, :] + b[:, :, :, 5:]
R = E.mean(2) - Y
np.set_printoptions(precision=2)

w = read("../191-cloud/weather").reshape(-1, 3, 6)
stable = np.max(abs(w[:, :, 2] / w[:, 1, 2, None] - 1), 1) <= 0.1
full = (V[:, :2] == 1).all(1)
sel = full & stable
train = sel & (day == 17)
test = sel & (day != 17)


M = read("moments").reshape(-1, 3, 13)
assert np.allclose(M[:, :, 1], a[0, :, :, 3], atol=1e-12)
power = b[0, :, 0, 4, None]
X = M[:, :2, 7:9] * power[:, :, None]
B = b[0, :, :, 5:].mean(1)[:, :2]
direct = D[0, :, :2]
T = Y[:, :2]
diff = T - B - direct
assert np.allclose(M[sel, :2, 6], M[sel, :2, 1])
coef = np.linalg.lstsq(X[train].reshape(-1, 2), diff[train].ravel(), rcond=None)[0]
print(coef.tolist())
x = np.linspace(0, 1, 1001)
f = 1 + coef[0] * x + coef[1] * x * x
print(f.min(), f.max(), x[f < 0].min() if np.any(f < 0) else None)
gain = np.median((T - B)[train] / direct[train], 0)
for mask in [train, test]:
    print(mask.sum(), "shift max", abs(M[mask, :2, 1:6] - M[mask, :2, 1, None]).max())
    print("Y<D", (T[mask] < direct[mask]).sum(0), "Y>D+B", (diff[mask] > 0).sum(0))
    print("impossible background", np.maximum(direct - T, 0)[mask].mean(0))
    print("impossible shade", np.maximum(diff, 0)[mask].mean(0))
    print("required background", ((T - direct) / B)[mask].mean(0))
    for pred in [direct + B, direct * gain + B, direct + B + X @ coef]:
        err = abs(pred - T)[mask]
        print(err.mean(), err.mean(0), err.max())
    print(
        "angular multiplier",
        ((X[mask] @ coef) / direct[mask] + 1).min(0),
        ((X[mask] @ coef) / direct[mask] + 1).max(0),
    )
Z = X[:, :, 0] - X[:, :, 1]
k = max(-1, ((diff[train] + X[train, :, 1]) * Z[train]).sum() / (Z[train] ** 2).sum())
print("constrained", k, -1 - k)
assert coef.sum() < -1 and k > 0
adjusted = direct + Z * k - X[:, :, 1]
for mask in [train, test]:
    err = abs(adjusted + B - T)[mask]
    print("positive", err.mean(), err.mean(0), err.max())
    delta = (M[mask, :2, 1:6] - M[mask, :2, 1, None]) * power[mask, :, None]
    print(
        "shift",
        np.sum(abs(delta) > 1e-6, axis=(0, 1)),
        delta.min((0, 1)),
        abs(delta - diff[mask, :, None]).mean((0, 1)),
    )
    print("best per point", abs(delta - diff[mask, :, None]).min(2).mean(0))
    print(
        "time",
        [
            tuple(map(float, z))
            for z in a[0, mask, 0, :2][np.any(abs(delta) > 1e-6, axis=(1, 2))]
        ],
    )
assert np.all(T[test, 0] > direct[test, 0] + B[test, 0])
assert (T[test, 1] < direct[test, 1]).sum() == 7
assert abs(adjusted + B - T)[test].mean() < abs(diff[test]).mean()

ks = np.array([-1, 0, 0.5, 1])
err = abs(
    M[:, :, 6, None] + ks * M[:, :, 7, None] - (1 + ks) * M[:, :, 8, None] - M[:, :, 9:]
)
print("moments", err.max(), sel.sum() * 2 * 8192 * len(ks), sel.sum() * 2 * 8192)
assert err.max() < 1e-14
