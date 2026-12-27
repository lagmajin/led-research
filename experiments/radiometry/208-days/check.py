from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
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

train = days <= 12
test = ~train
keep = train[sel]
fresh = read("../199-seats/background").reshape(-1, 3, 2, 6)
bg = np.concatenate([b[sel, :, 5:7], fresh[sel, 0, :, 3:5]], 1).mean(1)


def targets(y):
    return np.median(
        (y[sel[keep], :2] - bg[keep])
        / (hits[keep, :, 0, 2] * b[sel[keep], 0, 4, None]),
        axis=0,
    )


target = targets(Y)
assert np.array_equal(target, targets(np.where(train[:, None], Y, np.nan)))
_, w, T = read("spectrum").T
r = ((1.52 - 1) / (1.52 + 1)) ** 2
cap = ((1 - r) / (1 + r)) ** 2
D, B, K = [], [], []
for key in ["0", "50", "100"]:
    d = read("d" + key).reshape(-1, 3, 7)
    g = read("b" + key).reshape(-1, 2, 8)
    assert np.allclose(g[:, :, :5], b[:, :, :5]) and np.allclose(
        d[:, :, :3], a[:, :, :3]
    )
    assert np.all(d[:, :, 4:6] == d[0, 0, 4:6])
    K.append(d[0, 0, 4:6])
    D.append(d[:, :, 3] * g[:, 0, 4, None])
    B.append(g[:, :, 5:])
assert np.allclose(cap * (T ** K[2][:, None] @ w), np.minimum(cap, target))
assert np.allclose(2 * K[1], K[0] + K[2]) and K[0][1] == 1 and K[0][0] == K[2][0]
D, B = map(np.array, (D, B))
P = D[:, :, None, :] + B
E = P.mean(2)
dark = D[0] == 0
assert np.all((D == 0) == dark)
print("fit", keep.sum(), target, cap, K[2])
print(
    "no stable dates",
    np.unique(days[~np.isin(days, days[sel])]),
    (~dark[~np.isin(days, days[sel])]).sum(),
)
base = read("../206-split/d0").reshape(-1, 3, 7)[:, :, 3] * b[:, 0, 4, None] + read(
    "../206-split/b0"
).reshape(-1, 2, 8)[:, :, 5:].mean(1)
approx = E.copy()
approx[1] = np.sqrt(D[0] * D[2]) + np.sqrt(B[0].mean(1) * B[2].mean(1))


def score(x, y, mask):
    return abs(x[:, mask] - y[mask]).mean(1)


def choose(y):
    return score(approx, y, np.broadcast_to(train[:, None], Y.shape)).argmin()


choice = choose(Y)
assert choice == choose(np.where(train[:, None], Y, np.nan))
print("choice", choice)
for subset in [train, test]:
    for group in [np.ones_like(dark), ~dark, dark]:
        m = subset[:, None] & group
        err = abs(E[:, m] - Y[m])
        print(
            "N base MAE",
            m.sum(),
            round(abs(base[m] - Y[m]).mean(), 2),
            err.mean(1).round(2),
            "approx",
            score(approx, Y, m).round(2),
            "max",
            err.max(1).round(2),
        )
        if subset is test:
            print("seed", abs(P.transpose(0, 2, 1, 3)[:, :, m] - Y[m]).mean(2).round(2))
for day in np.unique(days[test]):
    for group in [~dark, dark]:
        m = (days == day)[:, None] & group
        if m.any():
            print(
                "day direct n base MAE bias",
                day,
                group is not dark,
                m.sum(),
                round(abs(base[m] - Y[m]).mean(), 2),
                score(E, Y, m).round(2),
                (E[:, m] - Y[m]).mean(1).round(2),
            )
print("midpoint samples", B[1, train].size)
lo = hits[keep, :, :, 5:7].min((0, 2)) - 0.05
hi = hits[keep, :, :, 7:9].max((0, 2)) + 0.05
h = hits[~keep]
inside = (
    (h[:, :, :, 5:7] >= lo[:, None, :]) & (h[:, :, :, 7:9] <= hi[:, None, :])
).all((2, 3))
outside = (
    ((h[:, :, :, 7:9] < lo[:, None, :]) | (h[:, :, :, 5:7] > hi[:, None, :]))
    .any(3)
    .all(2)
)
print("held stable n, inside/outside by seat", len(h), inside.sum(0), outside.sum(0))
m = test[:, None] & ~dark
print("direct unchanged by region 2", np.isclose(D[2], D[0])[m].sum(), m.sum())
for i in range(2):
    rows = sel[~keep]
    print("stable seat", i + 1, "direct delta, bg delta, residual")
    for x in [
        D[:, rows, i] - D[0, rows, i],
        B.mean(2)[:, rows, i] - B.mean(2)[0, rows, i],
        E[:, rows, i] - Y[rows, i],
    ]:
        print(x.mean(1).round(2))
assert choice == score(E, Y, np.broadcast_to(train[:, None], Y.shape)).argmin() == 2
assert abs(E[choice, test] - Y[test]).mean() < abs(base[test] - Y[test]).mean()
assert (
    abs(E[choice, test] - Y[test])[dark[test]].mean()
    > abs(base[test] - Y[test])[dark[test]].mean()
)
i, j = np.unravel_index(
    np.argmax(np.where(test[:, None], abs(E[choice] - Y), -1)), Y.shape
)
print(
    "worst day h seat visibility measured direct background",
    days[i],
    a[i, j, 1],
    j + 1,
    a[i, j, 2],
    Y[i, j],
    D[choice, i, j],
    B[choice, i, :, j].mean(),
)
print(
    "gain %",
    100
    * (1 - abs(E[choice, test] - Y[test]).mean() / abs(base[test] - Y[test]).mean()),
)
print("lower bound", D[choice, i, j] - Y[i, j])
assert D[choice, i, j] > Y[i, j]
for x in [D[choice], B[choice].mean(1)]:
    floor = np.maximum(x - Y, 0)
    assert np.all(floor <= abs(E[choice] - Y) + 1e-8)
    print(
        "fixed pass count mean floor direct subset",
        (floor[test] > 0).sum(),
        floor[test].mean(),
        floor[m].mean(),
    )
