"""Recheck the recorded GPU measurements with NumPy."""

import numpy as np
from pathlib import Path

root = Path(__file__).parent


def load(name):
    t, d = [np.loadtxt(root / (name + k + ".csv"), delimiter=",") for k in ["", "_direct"]]
    assert np.isfinite(t).all() and np.array_equal(t[:, :3], d[:, :3])
    assert np.all(d[d[:, 3] == 0, 5:] == 0)
    assert np.max(abs(t[:, 19:22])) < 1e-6  # analytic connection must not double count
    return np.c_[t, d[:, 5:]]


def fit(t):
    x = np.c_[t[:, 11], t[:, 8] - t[:, 11]]
    w = 1 / np.sqrt(np.maximum(t[:, 8], 100))
    return np.linalg.lstsq(w[:, None] * x, w * t[:, 3], rcond=None)[0]


def parts(t):
    full, sky, black, blacksky, empty, direct = np.split(t[:, 7:], 6, axis=1)
    return np.array([blacksky, sky - blacksky, black - blacksky, full - black - sky + blacksky, direct])


def uv(v):
    x, y, z = v.T
    return np.c_[4 * x, 9 * y] / (x + 15 * y + 3 * z)[:, None]


def scores(t, g):
    a, b = g
    ref = t[:, 3]
    full, sky = t[:, 7:10], t[:, 10:13]
    comp = parts(t)
    assert np.allclose(comp[:4].sum(0), full)
    fit = a * sky + b * (full - sky)
    methods = [full, fit, full + comp[4], fit + b * comp[4]]
    return np.array(
        [
            [
                abs(v[:, 1] - ref).mean(),
                (v[:, 1] - ref).mean(),
                np.max(abs(v[:, 1] - ref)),
                np.linalg.norm(uv(v) - uv(t[:, 4:7]), axis=1).mean(),
            ]
            for v in methods
        ]
    )


if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=5)
    train, test, extra = map(load, ["train", "test", "holdout"])
    assert not set(train[:, 0]) & set(test[:, 0]) and not set(extra[:, 0]) & set(
        np.r_[train[:, 0], test[:, 0]]
    )
    g = fit(train)
    print("gains", g)
    for name, t in [
        ("train", train),
        ("test", test),
        ("extra", extra),
        ("combined", np.vstack([test, extra])),
    ]:
        print(name, "base, gain, direct, both: MAE bias max delta_uv", scores(t, g))
        print("mean sky,sky facade,sun bounce,sun facade,direct", parts(t)[:, :, 1].mean(1))
    print("date seat observed base sky skyB solar solarB direct corrected")
    for day in (9, 11):
        t = test[(test[:, 0] == day) & (test[:, 1] == 16)]
        print(np.c_[t[:, [0, 2, 3, 8]], parts(t)[:, :, 1].T, t[:, 8] + t[:, 23]])
    assert scores(test, g)[2, 0] < scores(test, g)[0, 0]
    print("extra max direct", extra[:, 23].max())

    card = np.loadtxt(root / "card.csv", delimiter=",")[:, 1]
    exact = test[(test[:, 0] == 9) & (test[:, 1] == 16), 23]
    print("white card, explicit, error %", card, exact, 100 * abs(card - exact) / np.maximum(1, exact))
    assert np.allclose(card, exact, rtol=0.002, atol=1e-6)
    print("minute DNI", np.loadtxt(root / "timing.csv", delimiter=","))
    print("facade 9th", test[6, 8] - test[6, 14])
    assert scores(extra, g)[3, 0] > scores(extra, g)[0, 0]
