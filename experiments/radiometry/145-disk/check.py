from pathlib import Path
import numpy as np


def predictions(a):
    sky, sun = a[:, 6:13], a[:, 13:20]
    K = a[:, 21:28]
    weights = np.array([[0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0.5, 1, 1, 1, 1, 1, 0.5]])
    weights /= weights.sum(1, keepdims=True)
    indirect = sky * (a[:, 5] / sky[:, 3])[:, None] + sun * ((a[:, 4] - a[:, 5]) / 50000)[:, None]
    point = indirect[:, 3] + a[:, 20] * sun[:, 3]
    lag = sky[:, 4] * a[:, 5] / sky[:, 3] + sun[:, 4] * ((a[:, 4] - a[:, 5]) / 50000 + K[:, 3])
    return np.c_[point, (indirect + K * sun) @ weights.T, lag]


if __name__ == "__main__":
    a = np.loadtxt(Path(__file__).with_name("audit.csv"), delimiter=",")
    assert np.isfinite(a).all() and np.all(a[:, 9] > 0)
    assert np.all((a[:, 28:35] >= 0) & (a[:, 28:35] <= 1))
    pred = predictions(a)
    np.set_printoptions(precision=3, suppress=True)
    for days in [[9, 11], [2, 3], [13, 14], [2, 3, 13, 14], [17], [2, 3, 13, 14, 17]]:
        mask = np.isin(a[:, 0], days)
        err = pred[mask] - a[mask, 3:4]
        print(
            days,
            len(err),
            "MAE bias max mean_over",
            np.c_[abs(err).mean(0), err.mean(0), abs(err).max(0), np.maximum(0, err).mean(0)],
        )
    m = (a[:, 1] == 16) & (a[:, 2] == 1)
    print("16h day,ref,point,disk,3min,6min,lag,visible")
    print(np.c_[a[m, 0], a[m, 3], pred[m], a[m, 31]])
    k = abs(a[:, 21:28] - a[:, 35:42]) * a[:, 13:20]
    print("512 vs 4096 mean max lx", k.mean(), k.max())
    v = a[:, 31]
    m = (v > 0) & (v < 1)
    print("partial", m.sum())
    print(np.c_[a[m, :4], v[m], pred[m, :2]])
    assert k.max() < 500
    r = np.deg2rad(0.266)
    cosines = 1 - (1 - np.cos(r)) * (np.arange(4096) + 0.5) / 4096
    assert abs(cosines.mean() / ((1 + np.cos(r)) / 2) - 1) < 1e-12

    edges = np.loadtxt(Path(__file__).with_name("edge.csv"), delimiter=",")
    print("shade, minus1cm, center, plus1cm", edges[:, 3:])
    assert np.allclose(edges[:, 3] + edges[:, 5], 1)
    for days in [[17], [2, 3, 13, 14, 17]]:
        z = np.isin(a[:, 0], days)
        errors = pred[z] - a[z, 3:4]
        assert np.mean(abs(errors[:, 1])) < np.mean(abs(errors[:, 0]))
    assert np.allclose(a[:, 2], np.tile([1, 2, 3], 51))
