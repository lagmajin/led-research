from pathlib import Path
from itertools import permutations
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
i = np.where(a[:, 0, 0] == 11)[0]
minutes = np.rint(a[i, 0, 1] * 60).astype(int)
t = read("../146-limb/timing")
Y = np.array([t[(t[:, 0] == 11) & (t[:, 1] == h), 5].item() for h in minutes])
b = read("../190-yaw/b0").reshape(-1, 2, 8)
D = read("../197-allpaths/direct").reshape(-1, 3, 4)[i, 1, 1:] * b[i, 0, 4, None]
z = read("split").reshape(-1, 2, 3, 6, 6)
assert np.all(z[..., 0] == i[:, None, None, None])
assert np.all(z[..., 1] == np.array([1, 0])[:, None, None])
assert np.all(z[..., 2] == np.arange(3)[:, None])
assert np.all(z[..., 3] == [1991, 1992, 2001, 2002, 2003, 2004])
assert np.all(z[..., 4] == [65536] * 2 + [524288] * 4)
ref = read("../199-seats/background").reshape(-1, 3, 2, 6)[i, :, :, 4]
print("replay", abs(z[:, 0, :, :2, 5] - ref).max())
np.set_printoptions(precision=3, suppress=True)


def measure(pair, ratio=1, verbose=False):
    sky = pair[:, 1]
    refl = pair[:, 0] - sky
    parts = np.stack([D, refl, sky], axis=1)
    parts[:, :2] *= np.broadcast_to(ratio, len(i))[:, None, None]
    r = parts[:, :, 0].sum(1) - Y
    delta = parts @ np.array([0, 0.7, -1.35])
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    loss = abs(r[:, None] + delta @ bits.T)
    effect = loss[:, 7] - loss[:, 0]
    phi = np.zeros_like(delta)
    for path in permutations(range(3)):
        k = 0
        for j in path:
            nxt = k | (1 << j)
            phi[:, j] += (loss[:, nxt] - loss[:, k]) / 6
            k = nxt
    assert np.allclose(phi.sum(1), effect)
    loo = effect.sum() - effect
    assert np.allclose(loo, [np.delete(effect, j).sum() for j in range(len(i))])
    if verbose:
        print(np.c_[minutes, r, delta, phi, effect, loo])
    print(
        "MAE",
        loss[:, [0, 7]].mean(0),
        "sum",
        round(effect.sum(), 3),
        phi.sum(0),
        "loo",
        loo.min(),
        loo.max(),
        minutes[loo < 0],
    )
    return effect


old = measure(z[:, :, :, :2, 5].mean(3))
fresh = z[:, :, :, 2:, 5]
new = measure(fresh.mean(3), verbose=True)
for j in range(4):
    measure(fresh[:, :, :, j])
w = read("../191-cloud/weather").reshape(-1, 3, 6)[i]
measure(fresh.mean(3), 0.25 + 0.75 * w[:, 2, 5] / w[:, 1, 5])
assert abs(z[:, 0, :, :2, 5] - ref).max() < 0.03
assert np.array_equal(minutes[new.sum() - new < 0], [960, 966])
assert new.sum() > 0 and old.sum() > 0
print("boundary", np.degrees(np.arccos(1 - 0.7 / 1.35)))
h = D[:, 0] > 0
u = D[h, 1] / D[h, 0]
var = D[h, 2] / D[h, 0] - u * u
assert np.all(var >= -1e-12)
print(
    "angle",
    np.c_[minutes[h], np.degrees(np.arccos(1 - u)), D[h] @ np.array([0, 0.7, -1.35])],
)
print("max mean error", max(1.35 * D[h, 0] * var))
print("eval", len(i) * (len(i) - 1) * 2, len(i) * 2)
