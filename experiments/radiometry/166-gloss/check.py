from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


r = read("regions").reshape(4, 3, 2, 8)
m = read("meter").reshape(3, 4, 2, 2, 8).transpose(1, 0, 2, 3, 4)
assert np.all(m[..., :3] == r[:, :, :, None, :3])
assert np.all(r[:, :, :, 3] == [0, 1]) and np.all(r[:, :, 0, 2] == [0, 0.3, 0.08])
assert np.all(m[..., 3] == np.array([0, 50000])[:, None]) and np.all(
    m[..., 4] == [142, 153]
)
a = read("../145-disk/audit").reshape(-1, 3, 42)
idx = [
    np.flatnonzero((a[:, 0, 0] == d) & (a[:, 0, 1] == t / 10)).item()
    for d, t in r[:, 0, 0, :2]
]
K = read("../147-photo/width").reshape(-1, 3)[idx]
Y = a[idx, :, 3]
D = a[idx, 0, 16, None, None]
S = m[:, :, 0, :, 5:]
F = m[:, :, 1, :, 5:]
direct = D * K[:, None, :]
refl = (F - S) * D[..., None] / 50000
E = S + refl + direct[:, :, None, :]
err = abs(E.mean(2) - Y[:, None, :])
np.set_printoptions(precision=4, suppress=True)
print("MAE all except 9, by seat, maximum, max seed delta")
print(
    np.c_[
        err[1:].mean((0, 2)),
        err[1:].mean(0),
        err[1:].max((0, 2)),
        abs(E[:, :, 0] - E[:, :, 1]).max((0, 2)),
    ]
)
print("mean sky solar reflected direct by seat")
print(S[1:].mean((0, 2)), refl[1:].mean((0, 2)), direct[1:].mean(0))
x = read("../165-hdr/means").reshape(4, 3, 4)
assert np.allclose(x[:, 1], r[:, 0, 1, 4:], rtol=1e-4)
H = x[:, 0, ::2] / x[:, 0, 1::2]
sky = r[:, :, 0, 4:]
total = r[:, :, 1, 4:]
sun = total - sky
assert np.all(sun > 0)
R = total[:, :, ::2] / total[:, :, 1::2]
ev = abs(np.log2(R / H[:, None, :]))
print("ratios real, diffuse, .30, .08")
print(np.concatenate([H[:, None, :], R], axis=1))
print("EV mean max by material", ev[1:].mean((0, 2)), ev[1:].max((0, 2)))
print(
    "11 upper shadow sky, sun, sun fraction",
    np.c_[sky[-1, :, 1], sun[-1, :, 1], sun[-1, :, 1] / total[-1, :, 1]],
)
print("11 seat1 bound, max ratio for q range")
A = a[idx, 0, 10] / a[idx, 0, 9]
B = a[idx, 0, 17] / a[idx, 0, 16]
nextE = S[-1].mean(1) * A[-1] + (refl[-1].mean(1) + direct[-1]) * B[-1]
q = (E[-1].mean(1)[:, 0] - 1.2 * Y[-1, 0]) / (E[-1].mean(1)[:, 0] - nextE[:, 0])
assert np.all((q > 0) & (q < 1))
n = sky[-1] * A[-1] + sun[-1] * B[-1]
p = total[-1] + q[:, None] * (n - total[-1])
print(np.c_[q, np.maximum(p[:, ::2] / p[:, 1::2], n[:, ::2] / n[:, 1::2])])
strip = read("strip").reshape(4, 7, 15)
norm = strip / strip[:, :, -4:].mean(2, keepdims=True)
print("peak real diffuse .30 .08", norm[:, ::2, :10].max(2))
dif = abs(np.log2(norm[:, 2::2, :10] / norm[:, :1, :10]))
print("strip EV MAE max", dif[1:].mean((0, 2)), dif[1:].max((0, 2)))
print("11 limiting mixture lx", E[-1].mean(1) * (1 - q[:, None]) + nextE * q[:, None])
print(
    "sun fraction at peak",
    1
    - strip[-1, 1::2][np.arange(3), norm[-1, 2::2, :10].argmax(1)]
    / strip[-1, 2::2, :10].max(1),
)
assert dif[1:, 2].mean() < dif[1:, 1].mean() < dif[1:, 0].mean()
assert dif[1:, 2].max() > dif[1:, 1].max()
assert np.all(err[1:, 0].mean() < err[1:, 1:].mean((0, 2)))
assert np.all(np.maximum(p[:, 2] / p[:, 3], n[:, 2] / n[:, 3]) < H[-1, 1])
print("11 next all, relative error", nextE, nextE / Y[-1] - 1)
print("11 next seat 2", nextE[:, 1])

assert np.all(abs(nextE[1] / Y[-1] - 1) < 0.2)
perseed = S[-1] * A[-1] + (refl[-1] + direct[-1]) * B[-1]
print("seat 2 seeds and limit", perseed[1, :, 1], 1.2 * Y[-1, 1])
assert perseed[1, :, 1].min() < 1.2 * Y[-1, 1] < perseed[1, :, 1].max()
rr = read("repeat").reshape(2, 16, 5)
assert np.all(rr[:, :, 1] == np.arange(16600, 16616)) and np.all(
    rr[:, :, 0] == np.array([0, 50000])[:, None]
)
s, f = rr[:, :, 2:]
rep = s * A[-1] + ((f - s) / 50000 + K[-1]) * a[idx[-1], 0, 17]
print(
    "16 seeds mean, sd, se, min, max, above",
    rep.mean(0),
    rep.std(0, ddof=1),
    rep.std(0, ddof=1) / 4,
    rep.min(0),
    rep.max(0),
    np.sum(rep > 1.2 * Y[-1], axis=0),
)
