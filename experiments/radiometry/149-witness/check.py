"""Leave both sun-facing sensors out of the illumination estimate."""

from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(
        Path(__file__).resolve().parents[1] / (name + ".csv"), delimiter=","
    )


a = read("145-disk/audit").reshape(-1, 3, 42)
assert np.all(a[:, :, 2] == [1, 2, 3]) and np.all(a[:, :, :2] == a[:, :1, :2])
day, h = a[:, 0, :2].T
y = a[:, :, 3]
D = a[:, 0, 16:17]
s, f = read("147-photo/width_indirect").reshape(-1, 3, 2).transpose(2, 0, 1)
k = read("147-photo/width").reshape(-1, 3)
r = (f - s) / 50000
b = k + r
assert np.all(k[:, 2] == 0) and np.all(r[:, 2] > 0)
base = s + D * b
gain = y[:, 2:] / base[:, 2:]
beam = np.maximum(0, (y[:, 2:] - s[:, 2:]) / r[:, 2:])
ratio = gain * base
inv = s + beam * b
assert np.allclose(ratio[:, 2], y[:, 2])
assert np.allclose(inv[:, 2], np.maximum(s[:, 2], y[:, 2]))
pred = np.stack([base, ratio, inv], axis=-1)
err = np.abs(pred[:, :2] - y[:, :2, None])
if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print(
        "11 March hour, sky1, beam1, bounce1, measured1, measured2, measured3, model3, ratio1, inverse1"
    )
    m = day == 11
    print(
        np.c_[
            h,
            s[:, 0],
            D * k[:, :1],
            D * r[:, :1],
            y,
            base[:, 2],
            ratio[:, 0],
            inv[:, 0],
        ][m]
    )
    print("baseline, all-light gain, beam inversion: MAE, median, max lx")
    for d in [*np.unique(day), 0]:
        z = err[day == d] if d else err
        print(int(d), z.size // 3, z.mean((0, 1)), np.median(z, (0, 1)), z.max((0, 1)))
    print(
        "negative residuals, amplification median/max, peak beam",
        sum(y[:, 2] < s[:, 2]),
        np.median(b[:, :2] / r[:, 2:]),
        np.max(b[:, :2] / r[:, 2:]),
        beam.max(),
    )

    scores = read("149-witness/scores")
    linear = read("148-hdr/linear")
    for day0, h0, q, old, new, neg, contrast in scores:
        (i,) = np.flatnonzero((day == day0) & (h == h0 / 10))
        assert np.isclose(q, beam[i, 0] / D[i, 0]) and neg == 0
        data = linear[(linear[:, 0] == day0) & (linear[:, 1] == h0)]
        real, ggx = data[1, [3, 5]] / data[0, [3, 5]]
        print(
            "day q RGB-before/after desk-real/base/new",
            day0,
            round(q, 5),
            np.array([old, new, real, ggx, contrast]),
        )
        if day0 == 11:
            assert new > old and abs(ggx - real) < abs(contrast - real)
    assert len(scores) == 3 and err.shape == (51, 2, 3)
    assert np.all(err[:, :, 2].mean(1).reshape(-1) >= 0)
    assert all(
        err[day == t, :, 2].mean() < err[day == t, :, 0].mean() for t in np.unique(day)
    )
    assert err[:, :, 2].mean() < err[:, :, 1].mean() and np.median(
        err[:, :, 2]
    ) > np.median(err[:, :, 1])
