"""Direct-view UV excitation on RIT BFC-450 surfaces. Python + NumPy.

python check.py                    # offline, uses derived endpoint XYZs
python check.py --verify-rit       # recompute from the public ZIP in memory
python check.py --verify-rit file  # use a local copy of the same ZIP
"""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
URL = "https://www.rit-mcsl.org/StudentResearch/sgonzalez/Labsphere.zip"
DIGEST = "17b2077086fe4b08d7c376423e9159047656d3f74cd8dd2fd0713406916d8867"
SAMPLES = ("CIBA12", "HERPIORA", "HERPIGRE", "IXCSSTHL")
EX = np.arange(300, 781, 10)
EM = np.arange(380, 781, 10)
UV = np.array([330, 350, 360, 370])
# Columns contain bin powers, W/m² per 10 nm channel (not spectral density).
B = np.zeros((len(EX), 5))
B[EX >= 380, 0] = .05 / len(EM)
B[np.searchsorted(EX, UV), np.arange(1, 5)] = 1.
C = np.loadtxt(HERE.parents[1] / "simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv",
               delimiter=",")
assert np.array_equal(C[:, 0], np.arange(360, 831))
# Direct-view observer, y gives luminance in cd/m².
W = (683 / np.pi) * C[EM-360, 1:].T
STIMULI = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0],
                    [1, 0, 1, 0, 0], [1, 0, 0, .5, .5]]).T


def read_archive(source):
    if source == URL:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    else:
        data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("The selected archive does not match the RIT revision used here.")
    matrices = []
    with ZipFile(io.BytesIO(data)) as archive:
        for name in SAMPLES:
            rows = archive.read("Labsphere/" + name + ".BFC").splitlines()
            assert np.array_equal(np.array(rows[11].split()[1:], int), EX)
            values = np.loadtxt(rows[12:53])
            assert values.shape == (41, 50) and np.array_equal(values[:, 0], EM)
            matrices.append(values[:, 1:])
    return np.array(matrices)


def compare(T):
    rng = np.random.default_rng(128)
    # Exact for every mixture of the specified excitation basis; test linearity
    # against full BFC first, then quantify the effect of 32-bit cache arithmetic.
    mix = np.vstack([np.ones(4096), rng.random((4, 4096))])
    mix[1:] /= mix[1:].sum(axis=0)
    ref = W @ (T @ (B @ mix))
    table = W @ (T @ B)
    same = table @ mix
    f32 = table.astype(np.float32) @ mix.astype(np.float32)
    print("max |XYZ error|, float64 / float32", np.max(abs(ref-same)), np.max(abs(ref-f32)))
    assert np.max(abs(ref-same)) < 1e-10 and np.max(abs(ref-f32)) < 1e-4
    return table


def derive(source):
    raw = read_archive(source)
    # Nonnegative, Stokes-only model. Test sensitivity to signed measurements.
    T = np.maximum(raw, 0.) * (EM[:, None] >= EX)
    assert np.all(T[:, :, np.searchsorted(EX, UV)].sum(axis=1) < 1.)
    table = compare(T)
    model_y = (table @ STIMULI)[:, 1]
    raw_y = (W @ (raw @ (B @ STIMULI)))[:, 1]
    assert np.all(raw_y > 0)
    assert np.max(np.abs(model_y/raw_y-1)) < .03
    assert raw_y[0, 2] > raw_y[0, 1] and raw_y[3, 2] < raw_y[3, 1]
    print("max |Y change versus raw| %", np.max(np.abs(model_y/raw_y-1)) * 100)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-rit", nargs="?", const=URL)
    args = parser.parse_args()
    table = np.loadtxt(HERE / "response.csv", delimiter=",").reshape(len(SAMPLES), 3, 5)
    # Check the equivalent compressed observer even without the archive.
    # The following operator is a deterministic test fixture, not RIT data.
    fixture = np.random.default_rng(128).uniform(0., .01, (1, 41, 49))
    fixture *= (EM[:, None] >= EX)
    print("synthetic operator")
    compare(fixture)
    if args.verify_rit:
        print("RIT archive")
        np.testing.assert_allclose(derive(args.verify_rit), table, atol=1e-11, rtol=0.)
    # A renderer that discards lambda < 380 nm sees the same input in all cases.
    illuminants = B @ STIMULI
    visible = illuminants[EX >= 380]
    assert np.array_equal(visible, np.repeat(visible[:, :1], 4, axis=1))
    assert np.all(illuminants[EX < 380, 1:].sum(axis=0) == 1.)
    print("direct 360+370 mixture lux", 683 * np.mean(C[[0, 10], 2]))
    results = table @ STIMULI
    y = results[:, 1]
    xy = results[:, :2] / results.sum(axis=1, keepdims=True)
    loss = 100 * (1 - y[:, 0]/y[:, 3])
    assert np.min(loss) > 75 and y[0, 2] > y[0, 1] and y[3, 2] < y[3, 1]
    print("sample Y_base Y_330 Y_350 Y_360+370 loss% xy_base xy_360+370")
    for i, name in enumerate(SAMPLES):
        print(name, *("%.6f" % v for v in [*y[i], loss[i], *xy[i, :, 0], *xy[i, :, 3]]))
    # For fixed UV power the midpoint is the optimal constant in max abs Y error.
    half_range = .5 * abs(y[:, 1]-y[:, 2])
    print("one UV power channel min worst |Y error|", *half_range)
    assert half_range[0] > 2
    uv_y = table[[0, 3], 1, 1:3]
    print("determinant of two material UV responses", np.linalg.det(uv_y))
    assert abs(np.linalg.det(uv_y)) > 100
    base_cost, cache_cost, init_cost = 41*4 + 3*41, 3*4, 3*41*4
    print("products per excitation (before / after), setup, saved %",
          base_cost, cache_cost, init_cost, 100*(1-cache_cost/base_cost))


if __name__ == "__main__":
    main()
