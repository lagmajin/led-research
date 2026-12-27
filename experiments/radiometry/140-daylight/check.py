from pathlib import Path
import sys
import numpy as np

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[2] / "renderer"))
from sky140 import solar, atmosphere


def uv(x):
    den = x @ np.array([1, 15, 3])
    return x[..., :2] * [4, 9] / np.where(den > 0, den, np.nan)[..., None]


def load():
    a = np.loadtxt(base / "time.csv", delimiter=",")
    t = a[:, 0]
    ref = a[:, 1:13].reshape(-1, 3, 4)
    pred = a[:, 13:].reshape(-1, 3, 3)
    return t, ref[:, :, 0], ref[:, :, 1:], pred


def check():
    t, lux, m, p = load()
    s = np.loadtxt(base / "weather.csv", delimiter=",")
    assert len(t) == 101 and np.allclose(s[:, 0], t) and np.all(s[:, 4] == 8)
    w = solar(t)
    assert np.allclose((w**2).sum(0), 1) and w[0, 0] > 0 > w[0, -1]
    assert abs(w[2].max() - np.sin(np.deg2rad(32.5))) < 0.03
    E = p[:, :, 1]
    delta = E - lux
    valid = (lux >= 10) & (m[:, :, 1] > 0)
    de = np.linalg.norm(uv(p) - uv(m), axis=2)
    assert np.isfinite(de[valid]).all() and np.isfinite(delta).all()
    np.set_printoptions(precision=6, suppress=True, linewidth=160)
    print("times seats MAE bias RMSE normalizedMAE% r")
    print(
        len(t),
        np.mean(abs(delta), 0),
        delta.mean(0),
        np.sqrt((delta**2).mean(0)),
        100 * np.mean(abs(delta), 0) / lux.mean(0),
        [round(np.corrcoef(x, y)[0, 1], 6) for x, y in zip(E.T, lux.T)],
    )
    print(
        "all MAE, valid color N, mean median p95 max delta uv",
        np.mean(abs(delta)),
        valid.sum(),
        de[valid].mean(),
        np.percentile(de[valid], [50, 95, 100]),
    )
    print("seat time alt measured predicted lx u_v measured u_v predicted")
    for i in [0, 20, 40, 70, 80, 90, 100]:
        print(
            1,
            t[i],
            round(np.degrees(np.arcsin(w[2, i])), 3),
            lux[i, 0],
            round(E[i, 0], 3),
            uv(m)[i, 0],
            uv(p)[i, 0],
        )
    print("sky DHI range DNI raw range", s[:, 2].min(), s[:, 2].max(), s[:, 3].min(), s[:, 3].max())
    depth = np.loadtxt(base / "depth.csv", delimiter=",")
    err = 100 * (depth[:-1, 1:] / depth[-1, 1:] - 1)
    print("depth, 12 CET by seat, max abs change vs 30 %")
    print(depth[:, [0, 4, 5, 6]], np.max(abs(err), 1))
    assert np.max(abs(err[-1])) < 1
    nm = np.arange(380, 781)
    blue = []
    for h in (12, 16, 17):
        beam, diff = atmosphere(nm, solar(h)[2], 0)
        blue.append(beam[70] / beam[270])
        assert np.allclose(atmosphere(nm, solar(h)[2], 0.5)[0], beam * 0.5)
    assert np.all(np.diff(blue) < 0)
    print("clear beam 450/650 nm at 12,16,17", blue)
    # Disk irradiance integral of the normalized overcast law.
    x, q = np.polynomial.legendre.leggauss(12)
    u = (x + 1) / 2
    assert abs(q @ (u * (3 / 7) * (1 + 2 * u)) - 1) < 1e-12


if __name__ == "__main__":
    check()
