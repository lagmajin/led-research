from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


w = read("weather").reshape(-1, 2, 11)
a = read("../145-disk/audit").reshape(-1, 3, 42)
assert np.all(w[:, :, :2] == a[:, :1, :2]) and np.all(w[:, :, 2] == [0, 1])
d, h, k, dni, dhi, proj, ghi, mu, rec, sky, sun = w.T
assert np.all(mu > 0) and np.allclose(rec, np.maximum(0, (ghi - dhi) / mu))
np.set_printoptions(precision=3, suppress=True)
print(
    "max closure identity",
    abs((ghi - dhi - mu * dni) / mu - (ghi - dhi) / mu + dni).max(),
)
for x in [ghi - dhi - proj, ghi - dhi - proj[::-1], proj - mu * dni, rec - dni]:
    print(
        "mean abs p95 max", np.mean(abs(x)), np.percentile(abs(x), 95), np.max(abs(x))
    )
S, F = read("../147-photo/width_indirect").T.reshape(2, -1, 3)
K = read("../147-photo/width").reshape(-1, 3)
A = np.vstack([a[:, 0, 9:11].T, sky])
B = np.vstack([a[:, 0, 16:18].T, sun])
P = S * (A / a[:, 0, 9])[:, :, None] + (K + (F - S) / 50000) * B[:, :, None]
err = P - a[:, :, 3]
print("DNI same,next GHI same,next")
for mask in [d[0] > 0, d[0] != 11, d[0] == 11, d[0] == 17]:
    print(abs(err[:, mask]).mean((1, 2)))
print("max", abs(err).max((1, 2)))
i = np.flatnonzero((d[0] == 11) & (h[0] == 16)).item()
print(w[i])
print(np.c_[a[i, :, 3], P[:, i].T])
rgb = read("rgb")
print("minute EV full left sun monitor shade outside", rgb)
assert rgb[3, 2] < rgb[1, 2] and rgb[3, 4] > rgb[1, 4]
assert abs(err[2, i, 0]) > 20000 and abs(err[3, i, 0]) < 2000
assert abs(ghi - dhi - proj).mean() < abs(ghi - dhi - proj[::-1]).mean()
assert abs((ghi - dhi - mu * dni) / mu - (ghi - dhi) / mu + dni).max() < 1e-10
assert np.all(abs(err[2, :, :]).mean() > abs(err[0]).mean())
assert np.all(rgb[1::2, 6] < rgb[::2, 6])
