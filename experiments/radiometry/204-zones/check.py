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
for k in [1, 2, 3]:
    d = read(f"d{k}").reshape(-1, 3, 6)
    g = read(f"b{k}").reshape(-1, 2, 8)
    assert np.allclose(g[:, :, :5], b[:, :, :5]) and np.allclose(
        d[:, :, :3], a[:, :, :3]
    )
    assert np.allclose(
        d[:, :, 4:], (targets if k >= 2 else targets.mean(1, keepdims=True))[:, None]
    )
    direct = d[:, :, 3] * b[:, 0, 4, None]
    models.extend([direct[:, None] + B, direct[:, None] + g[:, :, 5:]])
P = np.stack(models)
err = abs(P.mean(2) - Y)
np.set_printoptions(precision=2)
stable = np.isin(np.arange(len(days)), sel)[:, None] & (np.arange(3) < 2)
for mask in [stable, D > 0, D == 0, D >= 0]:
    print(mask.sum(), err[:, mask].mean(1), err[:, mask].max(1))
    for seed in range(2):
        print(seed, abs(P[:, :, seed] - Y)[:, mask].mean(1))
for j in range(3):
    mask = D[:, j] == 0
    print(j + 1, err[:, mask, j].mean(1), (P[4, mask, :, j] - P[3, mask, :, j]).mean())
print("days")
for day in np.unique(days):
    print(int(day), err[:, days == day].mean((1, 2)))


assert np.all(
    [err[6, days == day].mean() < err[0, days == day].mean() for day in np.unique(days)]
)
assert err[6, D == 0].mean() > err[0, D == 0].mean()
assert err[6].max() > err[0].max()
assert np.allclose(P[[1, 3, 5]][:, :, 0, :][:, D == 0], B[:, 0, :][D == 0])
assert np.allclose(P[[1, 3, 5]][:, :, 1, :][:, D == 0], B[:, 1, :][D == 0])
print("reduction", 100 * (1 - err[6].mean() / err[0].mean()))
for i in [2, 4, 6]:
    print(
        "fixed background deviation",
        abs((P[i] - P[i - 1]).mean(1)).mean(),
        abs((P[i] - P[i - 1]).mean(1)).max(),
    )
print("calls", len(a) * 3 * 2)
