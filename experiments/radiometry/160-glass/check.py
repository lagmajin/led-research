from pathlib import Path
import numpy as np


def read(key):
    return np.loadtxt(Path(__file__).parent / (key + ".csv"), delimiter=",")


r = read("regions").reshape(4, 4, 3, 5, 10)
a = read("meter").reshape(4, 4, 2, 2, 8)
key = r[:, 0, 0, 0, :2]
gains = r[0, :, 0, 0, 2]
assert np.all(a[..., :2] == key[None, :, None, None, :])
assert np.all(a[..., 2] == gains[:, None, None, None])
assert np.all(a[..., 3] == np.array([0, 50000])[:, None]) and np.all(
    a[..., 4] == [142, 153]
)
assert (
    np.all(r[..., 4] == np.arange(5))
    and np.all(r[..., 5] > 0)
    and np.all(np.isfinite(r))
)
assert np.allclose(r[..., 6], r[:, :1, :, :, 6]) and np.allclose(
    r[..., 7], r[:, :, :1, :, 7]
)
assert np.all(r[..., 3] == np.array([0, -8, 8])[:, None])
audit = read("../145-disk/audit").reshape(-1, 3, 42)
ix = np.array(
    [
        np.flatnonzero((audit[:, 0, 0] == day) & (audit[:, 0, 1] == t / 10)).item()
        for day, t in key
    ]
)
K = read("../147-photo/width").reshape(-1, 3)[ix]
D = audit[ix, 0, 16]
S = a[:, :, 0, :, 5:]
B = (a[:, :, 1, :, 5:] - S) * D[None, :, None, None] / 50000
E = S + B + (K * D[:, None])[:, None, :]
Y = audit[ix, :, 3]
err = abs(E.mean(2) - Y)
print(
    "lux MAE all held-out, by seat", np.c_[err[:, 1:].mean((1, 2)), err[:, 1:].mean(1)]
)

assert np.array_equal(gains, [1, 2, 3, 4])
np.set_printoptions(precision=5, suppress=True)
print("held out EV ground building trees sky desk", r[1:, :, 0, :, 8].mean(0))
print("held out codes", r[1:, :, 0, :, 9].mean(0))
print("by date tree EV", r[1:, :, 0, 2, 8])
print("mean lux change glass off, leaf on, both", (E[1:, 1:] - E[0, 1:]).mean((1, 2)))
interaction = E[3] - E[1] - E[2] + E[0]
print(
    "max abs mean interaction, seed delta",
    abs(interaction.mean(1)).max(),
    abs(interaction[:, 0] - interaction[:, 1]).max(),
)
edges = read("edges").reshape(4, 5, -1, 6)
assert np.all(edges[:, :, :, 0] == key[:, 0, None, None]) and np.all(
    edges[:, :, :, 1] == np.arange(5)[None, :, None]
)
off = edges[:, :, :, 4]
print(
    "n columns, median, mean absolute offsets",
    off.shape[-1],
    np.median(off[1:], axis=(0, 2)),
    abs(off[1:]).mean((0, 2)),
)
for lo, hi in [(650, 1180), (770, 840), (990, 1080), (1120, 1180)]:
    mask = (edges[0, 0, :, 2] >= lo) & (edges[0, 0, :, 2] < hi)
    x = off[:, 0, mask]
    print(
        lo,
        hi,
        mask.sum(),
        np.median(x, axis=1),
        abs(x[1:]).mean(),
        abs(x[1:] - np.median(x[0])).mean(),
    )
rho = 0.17 * (0.5 + 0.65 * np.exp(-(((np.arange(380, 781) - 550) / 43) ** 2)))
print("max rho+tau", max(1.5 * rho))
assert max(1.5 * rho) < 1
assert np.all(r[1:, 2, :, 2, 8] < r[1:, 0, :, 2, 8])
assert np.all(r[1:, 1, :, 2, 8] > r[1:, 0, :, 2, 8])
assert np.all((E[1] - E[0]) < 0)
assert np.all(np.abs(off[1:, 1:]).mean((0, 2)) < 2)
assert np.max(np.abs(off[1:, :1]).mean()) > 15
