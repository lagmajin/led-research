"""Audit the measured texture inputs and relative spectra used by the renderer."""

from pathlib import Path
from PIL import Image
import numpy as np

root = Path(__file__).resolve().parent
w = np.arange(380.0, 781.0)
cmf = np.loadtxt(
    root.parent / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
xyz = np.stack([np.interp(w, cmf[:, 0], cmf[:, i]) for i in [1, 2, 3]], axis=1)
for name in ("CIE_std_illum_A_1nm.csv", "hdm-kf55.csv"):
    a = np.loadtxt(root / "local-data" / name, delimiter=",")
    sp = np.interp(w, *a.T)
    tri = np.trapezoid(sp[:, None] * xyz, w, axis=0)
    print(name, "xy", tri[:2] / tri.sum())
    assert np.all(tri > 0)
path = root / "local-data/outdoor87"
h = np.asarray(Image.open(path / "brick91.png"), float) / 65535
n = np.asarray(Image.open(path / "brick_wall_02_nor_gl_2k.jpg"), float) / 127.5 - 1
dy, dx = np.gradient(h, 2 / 2048)
# Bottom half held out to check a least squares slope fit on the top half.
for j, g in enumerate((dx, -dy)):
    valid = (n[:, :, 2] > 0.7) & (abs(g) < 12)
    train = valid.copy()
    train[1024:] = False
    test = valid & ~train
    s = -n[:, :, j] / np.maximum(n[:, :, 2], 0.01)
    coeff = np.mean(g[train] * s[train]) / np.mean(g[train] ** 2)
    ref = np.sqrt(np.mean(s[test] ** 2))
    err = np.sqrt(np.mean((s[test] - coeff * g[test]) ** 2))
    assert err < ref
    print(j, "slope fit m/unit, flat rms, fitted rms", coeff, ref, err)
