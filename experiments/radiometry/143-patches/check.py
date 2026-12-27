"""Compare untouched GPU XYZ against DL_NL. Only NumPy required."""

from pathlib import Path
import numpy as np

root = Path(__file__).parent
a = np.loadtxt(root.parent / "142-outdoor/audit.csv", delimiter=",")[96:144]


def uv(v):
    x, y, z = v.T
    return np.c_[4 * x, 9 * y] / (x + 15 * y + 3 * z)[:, None]


def score(b, start, end):
    ref = a[start:end]
    delta = b[start:end, 1] - ref[:, 4]
    c = np.linalg.norm(uv(b[start:end]) - uv(ref[:, 5:8]), axis=1)
    return np.array([abs(delta).mean(), delta.mean(), abs(delta).max(), c.mean(), c.max()])


np.set_printoptions(precision=6, suppress=True)
modes = [a[:, 8:]]
for i in range(5):
    v = np.loadtxt(root / f"m{i}.csv", delimiter=",")
    assert np.array_equal(v[:, :2], a[: len(v), 2:4])
    assert np.isfinite(v).all() and np.all(v[:, 2:] > 0)
    modes.append(v[:, 2:])
for start, end in [(0, 6), (0, 21), (21, 48), (0, 48)]:
    stats = np.array([score(b, start, end) for b in modes if len(b) >= end])
    print(start, end, "MAE bias max mean_duv max_duv", stats, sep="\n")
    if end > 0:
        assert np.all(stats[-1, [0, 3]] < stats[0, [0, 3]])
print("window measured, old, new")
print(np.c_[a[:21:3, 4], a[:21:3, 9], modes[-1][:21:3, 1]])
# Synthetic positive stress spectrum, no redistribution of SKYSPECTRA tables.
bands = np.linspace(1.4, 0.6, 401)
assert bands.shape == (401,) and np.all(bands > 0)
z = (np.arange(128) + 0.5) / 128
f = np.clip((z - 0.10452846) / (0.80901699 - 0.10452846), 0, 1)
q = z / z.sum()
m = q @ f
grid = (1 + f[:, None] * (bands - 1)) / (1 + m * (bands - 1))
err = np.max(abs(q @ grid - 1))
print("synthetic isotropic horizontal closure", err)
assert err < 1e-13
