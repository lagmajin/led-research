from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../145-disk/audit").reshape(-1, 3, 42)
train = a[:, 0, 0] == 9
D = a[:, 0, 16, None]
Y = a[:, :, 3]
K = np.stack([read(f"k{mm}").reshape(len(a), 9, 3) for mm in [0, 10]])
steps = np.arange(-20, 21, 5)


def background(b, mask):
    assert np.array_equal(b[:, 1:3], a[mask, 0, :2])
    return b[:, 3:6] + (b[:, 6:] - b[:, 3:6]) * D[mask] / 50000


def fit():
    b = read("base10")
    score = []
    for j, step in enumerate(steps):
        rows = b[(b[:, 0] == step) & (b[:, 1] == 9)]
        v = background(rows, train) + K[1, train, j] * D[train]
        score.append(abs(v - Y[train]).mean(0))
    scores = np.array(score)
    return np.c_[steps, scores, scores[:, :2].mean(1)]


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print(fit())
    score = fit()
    common = steps[score[:, -1].argmin()]
    sx, sy = steps[score[:, 1:3].argmin(0)]
    assert (common, sx, sy) == (20, 20, -10)
    direct = []
    bg = []
    for mm, x, y in [
        (0, 0, 0),
        (10, 0, 0),
        (10, common, common),
        (10, sx, sy),
        (10, 10, 10),
    ]:
        b = read(f"test{x}_{y}")[:, 1:] if x else read(f"base{mm}")[: len(a)]
        assert np.all(b[:, 0] == y)
        bg.append(background(b, slice(None)))
        direct.append(
            np.column_stack(
                [K[mm // 10, :, (dy + 20) // 5, j] for j, dy in enumerate([x, y, 0])]
            )
            * D
        )
    bg = np.array(bg)
    direct = np.array(direct)
    E = bg + direct
    err = abs(E - Y)
    test = ~train
    print("9 MAE, hold MAE, max, hold by seat")
    print(
        np.c_[
            err[:, train].mean((1, 2)),
            err[:, test].mean((1, 2)),
            err[:, test].max((1, 2)),
            err[:, test].mean(1),
        ]
    )
    print("day MAE baseline wide common independent 10")
    for day in np.unique(a[test, 0, 0]):
        print(day, err[:, a[:, 0, 0] == day].mean((1, 2)))
    print("vs wide mean abs differences direct and background")
    for v in [direct, bg]:
        print(abs(v[:, test] - v[1, test]).mean(1))
    print("direct 10 vs base max by seat", abs(direct[4] - direct[0]).max(0))
    print(
        "no background update MAE vs rerender",
        abs(direct[3, test] + bg[1, test] - Y[test]).mean(),
        abs(bg[3, test] - bg[1, test]).max(),
    )
    delta = abs(K[1, :, 2:] - K[0, :, :-2]) * D[:, None, :]
    print(
        "7 paired offsets mean max lx, number >1",
        delta.mean(),
        delta.max(),
        (delta > 1).sum(),
    )
    print(
        "paired background mean max",
        abs(bg[4] - bg[0]).mean(),
        abs(bg[4] - bg[0]).max(),
    )
    print("excluding 11", err[:, test & (a[:, 0, 0] != 11)].mean((1, 2)))
    print(
        "common vs baseline days won",
        sum(
            err[2, a[:, 0, 0] == day].mean() < err[0, a[:, 0, 0] == day].mean()
            for day in np.unique(a[test, 0, 0])
        ),
    )
    assert (
        err[3, train].mean() < err[2, train].mean()
        and err[3, test].mean() > err[2, test].mean()
    )
    assert abs(direct[4] - direct[0]).max() < 1 and abs(bg[4] - bg[0]).max() > 1
    assert np.all(K[:, :, :, 2] == 0)
    b4 = background(read("radius4"), slice(None))
    print(
        "radius background mean max, 4mm MAE",
        abs(b4 - bg[0]).mean(),
        abs(b4 - bg[0]).max(),
        abs(b4[test] + direct[0, test] - Y[test]).mean(),
    )
    assert err[2, test].mean() < err[0, test].mean()
    assert (
        err[2, test & (a[:, 0, 0] != 11)].mean()
        > err[0, test & (a[:, 0, 0] != 11)].mean()
    )
    assert delta.max() < 5
    m = (a[:, 0, 0] == 17) & (a[:, 0, 1] >= 15.9)
    print(
        "17 after 15:54 baseline bias, direct minus observed min, max",
        (E[0, m] - Y[m]).mean(0),
        (direct[0, m] - Y[m]).min(0),
        (direct[0, m] - Y[m]).max(0),
    )
