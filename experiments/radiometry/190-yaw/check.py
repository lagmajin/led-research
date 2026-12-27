from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


angles = [0, -5, 5]
a = np.stack([read(f"d{x}").reshape(-1, 3, 4) for x in angles])
b = np.stack([read(f"b{x}").reshape(-1, 2, 8) for x in angles])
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
for train in [True, False]:
    sel = (day == 17) == train
    print("train", train, sel.sum())
    for subset in [
        V >= 0,
        D[0] == 0,
        (V > 0) & (V < 1) & (D[0] > 0),
        (V == 1) & (D[0] > 0),
    ]:
        mask = sel[:, None] & subset
        if mask.any():
            print(mask.sum(), abs(R[:, mask]).mean(1))
    for j in range(2):
        mask = sel & (D[0, :, j] > 0)
        print(
            "seat", j + 1, mask.sum(), R[:, mask, j].mean(1), abs(R[:, mask, j]).mean(1)
        )
    print("seeds", abs(E[:, sel] - Y[sel, None, :]).mean((1, 3)))
best = abs(R[:, day == 17]).mean((1, 2)).argmin()
print("chosen", angles[best])
for d in np.unique(day):
    print(int(d), abs(R[:, day == d]).mean((1, 2)))
c = np.cos(np.deg2rad(5))
err = abs(D[2] - (2 * c * D[0] - D[1]))
for sel in [(V == 1) & (D[0] > 0), (V > 0) & (V < 1) & (D[0] > 0)]:
    print("closure", sel.sum(), err[sel].mean(), err[sel].max())
print("max visibility change", abs(a[:, :, :, 2] - V).max())
full = (V == 1) & (D[0] > 0)
partial = (V > 0) & (V < 1) & (D[0] > 0)
assert err[full].max() < 1e-8 and err[partial].max() > 90
assert best == 2
for seed in range(2):
    scores = abs(E[:, day != 17, seed] - Y[day != 17]).mean((1, 2))
    assert scores[best] < scores[0]
print("rays", full.sum() * 8192, (full.sum() + partial.sum()) * 8192 * 3)
print(
    "validation reduction",
    100 * (1 - abs(R[best, day != 17]).mean() / abs(R[0, day != 17]).mean()),
)
