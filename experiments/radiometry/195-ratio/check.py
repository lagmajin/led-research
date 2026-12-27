from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


angles = [0, 5, 14]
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


def angle(x):
    return np.rad2deg(np.arctan2(x[..., 1], x[..., 0]))


B = b[:, :, :, 5:].mean(2)
direct = Y - B
res = angle(D) - angle(direct)
theta = np.median(res[0, train])
print("fit", theta, res[0, train].min(), res[0, train].max(), np.median(res[0, test]))
assert round(theta) == 14 and np.all(direct[:, sel, :2] > 0)
for mask in [train, test, full & ~stable, (day != 17), day > 0]:
    print(
        mask.sum(),
        abs(R[:, mask, :2]).mean((1, 2)),
        abs(R[:, mask, :2]).max((1, 2)),
        abs(R[:, mask, 2]).mean(1),
    )
    if np.all(sel[mask]):
        print("angle", abs(res[:, mask]).mean(1), R[:, mask, :2].mean(1))
        for seed in range(2):
            print("seed", abs(E[:, mask, seed, :2] - Y[mask, :2]).mean((1, 2)))
for mask in [train, test]:
    print("span", np.polyfit(a[0, mask, 0, 1], res[0, mask], 1)[0])
for ang, k in enumerate(angles):
    pred = angle(D[0]) - k
    print(k, abs(pred[sel] - angle(D[ang, sel])).max())
gain = np.median((direct[0, train, :2] / D[0, train, :2]), 0)
print("gain", gain)
for mask in [train, test, day != 17]:
    err = B[0, mask, :2] + D[0, mask, :2] * gain - Y[mask, :2]
    print("gain error", abs(err).mean(), abs(err).max())
print("blocked", abs(R[:, D[0] == 0]).mean(1))
assert np.all(a[:, sel, :2, 2] == 1)
assert np.allclose(
    angle(D[:, sel]), angle(D[0, sel]) - np.array(angles)[:, None], atol=1e-10, rtol=0
)
assert (
    abs(R[2, test, :2]).mean() < abs(R[1, test, :2]).mean() < abs(R[0, test, :2]).mean()
)
assert abs(R[2, D[0] == 0]).mean() > abs(R[0, D[0] == 0]).mean()
print("test days", np.unique(day[test]), "gain", gain.tolist())
print("rays", sel.sum() * 2 * 8192 * 3, sel.sum() * 2 * 8192)
for mask in [train, test]:
    print(
        "gain angle",
        abs(angle(D[0, mask, :2] * gain) - angle(direct[0, mask, :2])).mean(),
    )
    print(
        "time trend",
        np.polyfit(
            a[0, mask, 0, 1],
            angle(D[0, mask, :2] * gain) - angle(direct[0, mask, :2]),
            1,
        )[0],
    )
