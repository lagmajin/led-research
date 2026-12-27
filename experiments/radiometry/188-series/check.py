from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sky_track import track


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


s = read("keys")
p = read("peaks")
archives = read("archive")
print("archive", len(archives), archives[:, 3].sum(), np.isnan(archives[:, 2]).sum())
for sel in [archives[:, 2] <= 1, archives[:, 2] > 100, archives[:, 2] > 300]:
    print(sel.sum(), archives[sel, 3].sum())
assert np.all(s[:, 7] == 1) and np.allclose(np.diff(s[:, 2]), 0.1)
center = [468, 350] + np.median(read("../184-track/meter")[:, 3:5], axis=0)
x = track(s[:, :3], p[p[:, 1] >= 0.6]) - center
original = p
p = read("all")
u = x / np.linalg.norm(x, axis=1)[:, None]
j = p[:, 0].astype(int)
y = p[:, 2:4] - center
rad = (y * u[j]).sum(1)
perp = np.linalg.norm(y - u[j] * rad[:, None], axis=1)
candidate = (p[:, 4] >= 10) & (np.linalg.norm(y - x[j], axis=1) > 20)
for cut in [0.4, 0.5, 0.6, 0.8]:
    valid = (p[:, 1] == cut) & candidate & (perp < 15)
    neg = np.unique(j[valid & (rad < 0)])
    pos = np.unique(j[valid & (rad > 0)])
    print(
        cut,
        "- + both",
        len(neg),
        len(pos),
        np.intersect1d(neg, pos),
        s[neg, 2].max() if len(neg) else "-",
        s[pos, 2].min() if len(pos) else "-",
    )
    if cut == 0.4:
        both = np.intersect1d(neg, pos)
        print(s[both, 2])
    if cut == 0.6:
        print("times", s[neg, 2], s[pos, 2])
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in s[:, 1:3]
    ]
)
a = read("direct").reshape(-1, 3, 4)
b = read("background").reshape(-1, 2, 8)
ids = b[b[:, 0, 1] == 1, 0, 0].astype(int)
assert np.array_equal(b[b[:, 0, 1] == 1, 0, 0], ids)
B = b[b[:, 0, 1] == 0]
C = B.copy()
C[ids] = b[b[:, 0, 1] == 1]
K = a[:, :, 3]
np.set_printoptions(precision=2)
print("visible", np.sum(K > 0, 0))
for mask in [s[:, 2] < 15.5, s[:, 2] >= 15.5, s[:, 2] > 0]:
    for arr in [B, C]:
        E = arr[:, :, 5:].mean(1) + K * arr[:, 0, 4, None]
        err = abs(E - Y)
        print(mask.sum(), err[mask].mean(), err[mask].mean(0))
print("cost", len(s) * 4, len(b) * 2)
assert np.array_equal(both, np.arange(14, 21))
assert np.allclose(a[:, :, :2], s[:, None, 1:3])
assert np.all(b[:, :, 2] == [187, 188])
assert len(ids) == len(np.unique(ids))
for seed in range(2):
    print(
        "seed",
        seed,
        [
            abs(arr[:, seed, 5:] + K * arr[:, seed, 4, None] - Y).mean()
            for arr in [B, C]
        ],
    )
for threshold in [5, 10, 15, 20]:
    valid = (p[:, 1] == 0.4) & candidate & (perp < threshold)
    print(
        "width",
        threshold,
        len(np.intersect1d(j[valid & (rad < 0)], j[valid & (rad > 0)])),
    )
print("scheduled", len(archives) - np.isnan(archives[:, 2]).sum())
