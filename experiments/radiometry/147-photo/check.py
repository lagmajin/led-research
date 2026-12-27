from pathlib import Path
import numpy as np

root = Path(__file__).parent


def load(name):
    return np.loadtxt(root / (name + ".csv"), delimiter=",")


def scores(e):
    return np.array([np.abs(e).mean(0), e.mean(0), np.abs(e).max(0)])


def predictions():
    a = load("../145-disk/audit")
    c = load("../146-limb/nom")[:, 3]
    pred = [a[:, 5] + a[:, 16] * (c + (a[:, 4] - a[:, 5]) / 50000)]
    for k in ["width", "mount"]:
        S, F = load(k + "_indirect").T
        pred.append(S + a[:, 16] * (load(k) + (F - S) / 50000))
    return np.c_[a[:, :4], *pred]


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    fit = load("fit")
    print(
        "RMS, width quantiles, range across priors",
        fit[0, -2:],
        fit[0, 16:19],
        fit[:, 17].min(),
        fit[:, 17].max(),
    )
    print("cameras", fit[0, 2:5], fit[0, 9:12])
    print("support xyz", load("support"))
    assert np.allclose(load("support")[1], fit[0, 19:22])
    r = load("edges")
    assert len(r) == 228 and np.all(r[:, 6:] > 0)
    for day in (17, 9, 13, 11, 0):
        v = r if day == 0 else r[r[:, 0] == day]
        print(day, "pixel MAE bias max", scores(v[:, 4:6] - v[:, 3:4]))
    a = predictions()
    assert a.shape == (153, 7) and np.all(np.isfinite(a))
    for mask in [a[:, 2] == 1, a[:, 2] > 0]:
        print(len(a[mask]), "lux MAE bias max", scores(a[mask, 4:] - a[mask, 3:4]))
    print(
        a[
            (a[:, 2] == 1)
            & (((a[:, 0] == 17) & (a[:, 1] == 15.8)) | ((a[:, 1] == 16) & np.isin(a[:, 0], [9, 11])))
        ]
    )
    assert abs(a[:, 6] - a[:, 3]).mean() > abs(a[:, 5] - a[:, 3]).mean()
    assert abs(a[a[:, 2] > 1, 5] - a[a[:, 2] > 1, 6]).max() < 5
