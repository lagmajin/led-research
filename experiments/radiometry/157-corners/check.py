from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


def disk(w, n):
    j = np.arange(n)
    c = 1 - (1 - np.cos(np.deg2rad(0.266))) * (j + 0.5) / n
    u = np.cross(w, [0, 0, 1])
    u = u / np.linalg.norm(u)
    phi = j * np.pi * (3 - np.sqrt(5))
    return c[:, None] * w + np.sqrt(1 - c * c)[:, None] * (
        np.cos(phi[:, None]) * u + np.sin(phi[:, None]) * np.cross(w, u)
    )


def check_area(w):
    # Independent midpoint integration of vertical chord lengths, without solving roots.
    q = disk(w, 1024)
    ratio = q[:, 0] / q[:, 1]
    l = np.clip(-1 + 0.5 * ratio, -1, 1)
    h = np.maximum(l, np.clip((-2.020 + 1.589178502479551 * ratio) / 0.008, -1, 1))
    a = abs(q[:, 2] / q[:, 0])
    b = np.where(q[:, 2] >= 0, 1.454 - 2.095 * a, 0.442 - 2.125 * a) / 0.008
    u = l[:, None] + (h - l)[:, None] * ((np.arange(512) + 0.5) / 512)
    r = np.sqrt(np.maximum(0, 1 - u * u))
    return (
        (h - l) * (r + np.clip(b[:, None] - a[:, None] * u, -r, r)).mean(1)
    ).mean() / np.pi


z = read("corners")
assert z.shape == (163, 8) and np.all((z[:, 3:] >= 0) & (z[:, 3:] <= 1))
assert np.allclose(z[:91, :3], read("../156-strip/area")[:, 2:5])
inds = np.r_[0:91:10, 91:163:2]
err = np.array([check_area(z[i, :3]) for i in inds]) - z[inds, 3]
print("midpoint n mean max", len(inds), abs(err).mean(), abs(err).max())
print(
    "old model, new and trace",
    np.c_[read("../156-strip/height")[:, :2], z[91:95, 4], z[91:95, 7]],
)
for x in [z[:91], z[95:129], z[129:], z]:
    e = abs(x[:, 3:7] - x[:, 7:])
    print(len(x), "MAE, peak vs 131072", np.c_[e.mean(0), e.max(0)])
print("ground directions window vs sky maximum", z[129:, 7].max(), read("sky").max())
b = read("bench")
for n, k in [(1024, 0), (32768, 0), (32768, 1)]:
    t = b[(b[:, 0] == n) & (b[:, 1] == k), 3]
    assert len(t) == 7
    print(n, k, np.quantile(t, [0, 0.5, 1]))
assert abs(err).max() < 0.0001
assert abs(z[:, 4] - z[:, 7]).max() < 0.002
assert np.all(z[92:95, 3:] == 0)
assert read("sky").max() == 0 and z[129:, 7].max() > 0.68
