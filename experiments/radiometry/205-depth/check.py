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
bg = np.concatenate([b[sel, :, 5:7], fresh[sel, 0, :, 3:5]], 1).mean(1)
tau = (Y[sel, :2] - bg) / (hits[:, :, 0, 2] * b[sel, 0, 4, None])
targets = np.array([np.median(tau[days[sel] != day], axis=0) for day in days])
f0 = (1 - ((1.52 - 1) / 2.52) ** 2) / (1 + ((1.52 - 1) / 2.52) ** 2)
print("cap", np.unique(days[targets[:, 0] > f0 * f0]), np.sum(targets[:, 0] > f0 * f0))
print("tau range", targets.min(0), targets.max(0), f0 * f0)
D = a[:, :, 3] * b[:, 0, 4, None]
B = b[:, :, 5:]
models = [D[:, None] + B]

nm, W, T = read("spectrum").T
assert np.all((T > 0) & (T < 1)) and np.isclose(W.sum(), 1)
cie = read("../../simulation/57-cie-multibounce/CIE_xyz_1931_2deg")[20:421]
assert np.array_equal(cie[:, 0], nm)


cie[[0, -1], 1:] *= 0.5


def xy(v):
    xyz = v @ cie[:, 1:]
    return xyz[..., :2] / xyz.sum(-1, keepdims=True)


print("equal", xy(np.ones_like(T)))
for k in ["../204-zones/3", "-50", "0", "50"]:
    gray = k.startswith(".")
    prefix = "../204-zones/" if gray else ""
    key = "3" if gray else k
    d = read(prefix + "d" + key).reshape(-1, 3, 6 if gray else 7)
    g = read(prefix + "b" + key).reshape(-1, 2, 8)
    assert np.allclose(g[:, :, :5], b[:, :, :5]) and np.allclose(
        d[:, :, :3], a[:, :, :3]
    )
    if not gray:
        depth = d[:, 0, 4:6]
        assert np.allclose(depth[:, None], d[:, :, 4:6])
        spec = f0**2 * T ** depth[:, :, None]
        diff = abs(spec @ W - np.minimum(f0**2, targets))
        print(k, "cache", d[:, -1, -1].sum(), len(d) * 6, "diff", diff.max())
        assert diff.max() < 1e-11
        if k == "0":
            print("depth", depth.min(0), depth.max(0))
            print("dxy", np.linalg.norm(xy(spec) - xy(np.ones_like(T)), axis=-1).max(0))
    direct = d[:, :, 3] * b[:, 0, 4, None]
    models.append(direct[:, None] + g[:, :, 5:])
P = np.stack(models)
err = abs(P.mean(2) - Y)
np.set_printoptions(precision=2)
stable = np.isin(np.arange(len(days)), sel)[:, None] & (np.arange(3) < 2)
for mask in [stable, D > 0, D == 0, D >= 0]:
    print(mask.sum(), err[:, mask].mean(1), err[:, mask].max(1))
    for seed in range(2):
        print(seed, abs(P[:, :, seed] - Y)[:, mask].mean(1))
for j in [1, 2, 4]:
    dif = abs((P[j] - P[3]).mean(1))
    print(j, dif.mean(), dif.max())
assert np.allclose(W, cie[:, 2] / cie[:, 2].sum())
assert np.all(np.diff(err[2:, D == 0].mean(1)) > 0)
assert np.all(np.diff(err[2:, D > 0].mean(1)) < 0)
assert abs((P[1] - P[3]).mean(1)).mean() < 10
assert err[4].max() > err[0].max()
print("change percent", 100 * (1 - err[4].mean() / err[0].mean()))
print(
    "gray diff max xy",
    np.unravel_index(
        np.linalg.norm(xy(spec) - xy(np.ones_like(T)), axis=-1).argmax(), targets.shape
    ),
)
