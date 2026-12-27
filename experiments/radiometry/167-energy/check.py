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

quad = read("quad").reshape(2, 3, 4, 6)
for g, Q in zip([0.3, 0.08], quad):
    target, spec, base = read(f"params{g}").T
    assert len(target) == 401 and np.all((base >= 0) & (base <= 1))
    a = Q[:, 0, 4:]
    b = Q[:, 1, 4:] - a
    assert np.allclose(0.5 * b + a, Q[:, 2, 4:], atol=1e-6)
    assert np.allclose(0.3 * b + 0.95 * a, Q[:, 3, 4:], atol=1e-6)
    I = a[:, 0, None] * spec + b[:, 0, None] * base
    print(
        g,
        "target range, reduced bins, max errors 48 96 144, original max, directional max",
        target.min(),
        target.max(),
        (spec < 1).sum(),
        abs(I - target).max(1),
        abs(a[-1, 0] + b[-1, 0] * target - target).max(),
        abs(a[-1, 1] * spec + b[-1, 1] * base - target).max(),
    )
    assert abs(I[-1] - target).max() < 1e-6 and abs(I[1] - target).max() < 1e-4
print(
    "MAE, max, seat2 reflected, seed delta",
    np.c_[
        err[1:].mean((0, 2)),
        err[1:].max((0, 2)),
        refl[1:, :, :, 1].mean((0, 2)),
        abs(E[:, :, 0] - E[:, :, 1]).max((0, 2)),
    ],
)
for name in ["../166-gloss/", ""]:
    strip = read(name + "strip").reshape(4, 7, 15)[:, ::2, :]
    norm = strip / strip[:, :, -4:].mean(2, keepdims=True)
    z = norm[:, :, :10]
    peak = 490 + 10 + 20 * z.argmax(2)
    v = np.maximum(z - 1, 0)
    width = 20 * v.sum(2) / np.maximum(v.max(2), 1e-12)
    print(name, "peak, width real .30 .08", peak[:, [0, 2, 3]], width[:, [0, 2, 3]])
    dif = abs(np.log2(z[1:, 1:] / z[1:, :1]))
    print("EV mean max", dif.mean((0, 2)), dif.max((0, 2)))
    print(
        "peak MAE width MAE",
        abs(peak[1:, 2:] - peak[1:, :1]).mean(0),
        abs(width[1:, 2:] - width[1:, :1]).mean(0),
    )
verify = read("verify")
delta = verify[:, 2] - target[verify[:, 1].astype(int) - 380]
print("loaded max abs %.9g" % abs(delta).max())
assert abs(delta).max() < 1e-5
assert width[1:, 2].mean() > width[1:, 3].mean()
assert np.all(peak[1:, 2] == peak[1:, 0])
assert dif[:, 2].mean() < dif[:, 1].mean() and dif[:, 2].max() > dif[:, 1].max()
assert refl[1:, 2, :, 1].mean() > refl[1:, 1, :, 1].mean()
