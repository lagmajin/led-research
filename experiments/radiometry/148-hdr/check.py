"""Offline checks on measured and simulated summaries."""

from pathlib import Path
import numpy as np

root = Path(__file__).parent


def load(name):
    return np.loadtxt(root / (name + ".csv"), delimiter=",")


def lux():
    a = load("../145-disk/audit")
    direct = load("../147-photo/width")
    S, F = load("../147-photo/width_indirect").T
    old = S + a[:, 16] * (direct + (F - S) / 50000)
    cases = load("linear")[::5, :2]
    idx = np.concatenate([np.where((a[:, 0] == day) & (a[:, 1] == h / 10))[0] for day, h in cases])
    data = [a[idx, 3], old[idx]]
    for key in ["meter", "matte_meter"]:
        full, sky = load(key).T
        data.append(full + direct[idx] * a[idx, 16])
    return np.column_stack(data)


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    spectrum = load("reflectance")
    assert np.array_equal(spectrum[:, 0], np.arange(380, 781))
    print("equal-energy table,screen,frame", np.average(spectrum[:, 2:], axis=0, weights=spectrum[:, 1]))
    print("BGR exponent scale diagonal", load("response"))
    print("sensor matrix and scalar exposure", load("camera"))
    a = load("linear").reshape(4, 5, -1)[:, :, 3:]
    print("region ratios", np.mean((a / a[:, :1])[1:], axis=0))
    tile = load("tiles").reshape(4, 18, 32, -1)[:, :, :, 3:]
    assert np.all(tile > 0)
    # Spatial shape only: remove the median log exposure for each image.
    residual = np.log2(tile[:, :, :, 1:] / tile[:, :, :, :1])
    residual -= np.median(residual, axis=(1, 2), keepdims=True)
    print(
        "spatial abs log2 median,90%,max",
        np.percentile(abs(residual[1:]), [50, 90, 100], axis=(0, 1, 2)),
    )
    rgb = load("display").reshape(4, 11, -1)
    print("test RGB MAE full and screen", rgb[1:].mean(0)[:, [3, 6]])
    print("per day full", rgb[:, :, 3][:, [0, 6, 2, 3, 8, 9, 10]])
    e = load("edges").reshape(4, 57, -1)
    print("edge MAE", abs(e[1:, :, 4:] - e[1:, :, 3:4]).mean((0, 1)))
    z = lux().reshape(4, 3, -1)
    print("lux test MAE", abs(z[1:, :, 1:] - z[1:, :, :1]).mean((0, 1)))
    print("lux desk 1", z[:, 0, :])
    assert np.all(rgb[1:, 3, 3] < rgb[1:, 0, 3])
    assert np.all(rgb[1:, 5, 3] < 8)
    assert np.allclose(rgb[:, :, 2], np.arange(11))
    assert np.all(z > 0)
