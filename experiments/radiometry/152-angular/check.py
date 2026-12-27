"""Cross-day angular and scalar controls. Uses saved GPU quadrature."""

from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


v = read("vectors")
a = read("../145-disk/audit").reshape(-1, 3, 42)
assert (
    np.allclose(v[:, :2], a[:, 0, :2])
    and np.all(v[:, 13] > 0)
    and v[:, 14].max() < 1e-13
)
s, f = read("../147-photo/width_indirect").reshape(-1, 3, 2).transpose(2, 0, 1)
D = a[:, 0, 16]
y = a[:, :2, 3]
day = v[:, 0]
indirect = (s + D[:, None] * (f - s) / 50000)[:, :2]
k = np.c_[-v[:, 6], -v[:, 11]]
assert np.allclose(k, read("../147-photo/width").reshape(-1, 3)[:, :2], atol=1e-8)
full = (v[:, 5] == 1) & (v[:, 9] == 1)
assert np.allclose(v[full, 6:9], v[full, 10:13])
direct = D[:, None] * k
res = y - indirect
base = direct + indirect
# Seat 1 acts as a contemporaneous reference only when both see the entire disk.
shared = np.maximum(0, res[:, 0] / np.maximum(k[:, 0], 1.0e-12))
angles = np.deg2rad(np.arange(-25, 26))
K = v[:, 10, None] * np.sin(angles) - v[:, 11, None] * np.cos(angles)
assert np.allclose(K[:, 25], k[:, 1])


def fit(train):
    pred = direct[:, 1]
    g = (res[train, 1] @ pred[train]) / (pred[train] @ pred[train])
    tilt = np.square(D[train, None] * K[train] - res[train, 1, None]).mean(0).argmin()
    return g, tilt


def predict(train):
    g, j = fit(train)
    return (
        indirect[:, 1, None]
        + np.c_[
            direct[:, 1],
            shared * k[:, 1],
            g * direct[:, 1],
            D * K[:, j],
            g * shared * k[:, 1],
        ]
    )


train = full & (day == 17)
test = full & ~train
pred = predict(train)
err = np.abs(pred - y[:, 1, None])
if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    print("max vector discrepancy", v[:, 14].max(), "min dot", v[:, 13].min())
    g, j = fit(train)
    print("g, shift", g, j - 25)
    print(
        "17 h, measured, indirect, direct, implied gains 1/2, common predicted, isolated g, isolated yaw"
    )
    print(
        np.c_[
            v[train, 1],
            y[train, 1],
            indirect[train, 1],
            direct[train, 1],
            res[train] / direct[train],
            pred[train, 1:4],
        ]
    )
    print("day, n, MAE old/shared/g/yaw/g+shared, gain, yaw")
    for d in sorted(set(day)):
        m = full & (day == d)
        b, l = fit(m)
        print(int(d), m.sum(), err[m].mean(0), round(b, 3), l - 25)
    for m in [test, test & (D >= 30000), test & (D < 30000), ~full]:
        print(m.sum(), err[m].mean(0), err[m].max(0))
    loo = np.zeros_like(pred)
    for d in sorted(set(day)):
        m = full & (day == d)
        loo[m] = predict(full & ~m)[m]
    print("leave day out MAE", abs(loo[full] - y[full, 1, None]).mean(0))

    ex = read("extra")
    assert (
        not set(map(tuple, v[:, :2])).intersection(map(tuple, ex[:, :2]))
        and np.isfinite(ex).all()
    )
    assert (
        np.all(abs(ex[:, 22]) <= 5)
        and np.all(
            ex[:, 2] * np.sin(angles[j]) - ex[:, 3] * np.cos(angles[j])
            > np.sin(np.deg2rad(0.266))
        )
        and ex[ex[:, 13] > 0, 14].max() < 1e-13
    )
    print("backside cases, max error", sum(ex[:, 13] <= 0), ex[:, 14].max())
    assert ex[:, 14].max() > 0.01
    timing = read("../146-limb/timing")
    Y = np.array(
        [
            timing[(timing[:, 0] == d) & (timing[:, 1] == round(h * 60)), 4:6].reshape(
                2
            )
            for d, h in ex[:, :2]
        ]
    )
    power = ex[:, 15]
    bg = ex[:, 16:18] + power[:, None] * (ex[:, 19:21] - ex[:, 16:18]) / 50000
    vis = (ex[:, 5] == 1) & (ex[:, 9] == 1)
    x = -ex[:, 6]
    z = -ex[:, 11]
    ref = np.maximum(0, Y[:, 0] - bg[:, 0]) / np.maximum(x, 1e-12)
    yawed = ex[:, 10] * np.sin(angles[j]) + z * np.cos(angles[j])
    estimates = (
        bg[:, 1, None]
        + np.c_[power * z, ref * z, g * power * z, power * yawed, g * ref * z]
    )
    errors = abs(estimates - Y[:, 1, None])
    print("new full, XXX, max power, sum")
    print(vis.sum(), ex[vis, 23].sum(), power[vis].max(), len(ex))
    new = ~np.isin(ex[:, 0], day)
    for m in [
        vis,
        vis & new,
        vis & new & (ex[:, 23] == 0),
        vis & ~new,
        vis & ~new & (ex[:, 0] != 17),
        vis & (power > 30000),
        ~vis,
    ]:
        if m.any():
            print(m.sum(), errors[m].mean(0), errors[m].max(0))
    for d in sorted(set(ex[:, 0])):
        m = vis & (ex[:, 0] == d)
        if m.any():
            print(int(d), m.sum(), errors[m].mean(0))

    print(
        "late, XXX, new-day max power",
        sum(vis & ~new),
        ex[vis & ~new, 23].sum(),
        power[vis & new].max(),
    )
    print(
        "angle range",
        np.degrees(np.arccos(-v[train, 3])).min(),
        np.degrees(np.arccos(-v[train, 3])).max(),
    )
    assert len(ex) == 52 and train.sum() == 7 and test.sum() == 29
    assert np.all(res[train, 0] > direct[train, 0]) and np.all(
        res[train, 1] < direct[train, 1]
    )
    assert err[test, 4].mean() < err[test, 0].mean()
    assert errors[vis & new, 4].mean() > errors[vis & new, 0].mean()
    assert np.allclose(
        K[full],
        (v[full, 10:13] @ np.stack([np.sin(angles), -np.cos(angles), angles * 0])),
    )

    # Use weather-only baseline if no reference is available or the sun is weak.
    for threshold in [1000, 10000, 30000]:
        print("weather gate", threshold)
        for z, E, P, V in [
            (test, err, D, full),
            (vis & new, errors, power, vis),
            (vis & ~new, errors, power, vis),
            (vis, errors, power, vis),
        ]:
            use = V & (P >= threshold)
            print(sum(z & use), np.where(use, E[:, 4], E[:, 0])[z].mean())
    assert errors[vis & ~new, 4].mean() < errors[vis & ~new, 0].mean()
    assert np.all(ex[vis & ~new, 23] == 1)
    diagnostic=read("diagnostic")
    assert np.allclose(diagnostic[:,:2],ex[:,:2])
    assert np.allclose(diagnostic[:,2],estimates[:,0])
    assert np.allclose(diagnostic[:,3],np.where(vis&(power>=1000),estimates[:,4],estimates[:,0]))
