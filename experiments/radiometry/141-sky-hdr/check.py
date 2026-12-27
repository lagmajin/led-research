from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent


def uv(x):
    return x[..., :2] * [4, 9] / (x @ [1, 15, 3])[..., None]


def test():
    a = np.loadtxt(base / "audit.csv", delimiter=",").reshape(8, 27, 12)
    assert np.array_equal(a[:, 0, 0], np.arange(8))
    assert np.all(a[0, :, 1:8] == a[:, :, 1:8]) and np.isfinite(a).all()
    fit = (a[0, :, 1] == 5) & (a[0, :, 2] <= 12)
    assert fit.sum() == 6
    for i, j in [(5, 2), (7, 6)]:
        gain = a[j, fit, 4].sum() / a[j, fit, 9].sum()
        print("gain", i, gain)
        assert np.allclose(gain, a[i, :, 11])
    b = a[:, ~fit]
    err = b[:, :, 9] - b[:, :, 4]
    mae = abs(err).mean(1)
    dist = np.linalg.norm(uv(b[:, :, 5:8]) - uv(b[:, :, 8:11]), axis=-1)
    print("mode bias MAE max abs delta_uv mean max")
    for i in range(8):
        print(i, *np.round([err[i].mean(), mae[i], abs(err[i]).max(), dist[i].mean(), dist[i].max()], 6))
    print(
        "reductions %", 100 * (1 - mae[[1, 5, 7]] / mae[0]), 100 * (1 - dist[7].mean() / dist[0].mean())
    )
    assert mae[5] < mae[7] < mae[1] < mae[0] and dist[7].mean() < dist[0].mean()
    for i, j in [(1, 0), (2, 1), (3, 2), (4, 2)]:
        print("effect lx", i, j, np.mean(b[i, :, 9] - b[j, :, 9]), np.max(abs(b[i, :, 9] - b[j, :, 9])))
    print("day time seat1 measured base hdr angle calibrated splitGain")
    for k in range(0, b.shape[1], 3):
        print(*np.round(np.r_[b[0, k, [1, 2, 4]], b[[0, 1, 2, 5, 7], k, 9]], 2))
    t = np.loadtxt(base / "sensitivity.csv", delimiter=",").reshape(5, 3, 6)
    print("max sensitivity %", np.max(abs(100 * (t[1:, :, 3:] / t[0, :, 3:] - 1)), axis=(1, 2)))
    assert np.allclose(t[0, :, 3:], a[2, 12:21, 9].reshape(3, 3), rtol=0.001)
    # Area-weighted hemisphere: equal bins in zenith cosine and azimuth.
    mu = (np.arange(128) + 0.5) / 128
    assert np.isclose(2 * mu.mean(), 1)
    # Single-pass optical absorption relative to a pane normal.
    path = 1 / np.sqrt(1 - (1 - np.cos(np.deg2rad([0, 60, 80])) ** 2) / 1.52**2)
    assert path[0] == 1 and np.all(np.diff(path) > 0)
    print("path length ratios", path)


if __name__ == "__main__":
    test()
