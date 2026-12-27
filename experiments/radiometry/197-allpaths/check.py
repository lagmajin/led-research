from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


angles = [0]
a = np.stack(
    [
        read(("../190-yaw/" if x != 14 else "") + f"d{x}").reshape(-1, 3, 4)
        for x in angles
    ]
)
b = np.stack(
    [
        read(("../190-yaw/" if x != 14 else "") + f"b{x}").reshape(-1, 2, 8)
        for x in angles
    ]
)
assert np.all(b[:, :, :, 2] == [187, 188])
assert np.all(b[:, :, :, 0] == np.arange(119)[:, None])
assert np.allclose(a[:, :, :, :2], a[0, :, 0:1, :2])
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[0, :, 0, :2]
    ]
)
assert np.isfinite(Y).all()
day = a[0, :, 0, 0]
D = a[:, :, :, 3] * b[:, :, 0, 4, None]
V = a[0, :, :, 2]
E = D[:, :, None, :] + b[:, :, :, 5:]
R = E.mean(2) - Y
np.set_printoptions(precision=2)

w = read("../191-cloud/weather").reshape(-1, 3, 6)
stable = np.max(abs(w[:, :, 2] / w[:, 1, 2, None] - 1), 1) <= 0.1
full = (V[:, :2] == 1).all(1)
sel = full & stable
train = sel & (day == 17)
test = sel & (day != 17)


k = 0.3379763409528414
m = read("direct").reshape(-1, 3, 4)
assert np.allclose(m[:, :, 1], a[0, :, :, 3], rtol=0, atol=1e-12)
D1 = (m[:, :, 1] + k * m[:, :, 2] - (1 + k) * m[:, :, 3]) * b[0, :, 0, 4, None]
s = read("background").reshape(-1, 2, 2, 6)
assert np.all(s[:, :, :, 0] == np.arange(119)[:, None, None])
assert np.all(s[:, :, :, 1] == np.array([1, 0])[:, None])
assert np.all(s[:, :, :, 2] == [187, 188])
B = s[:, 0, :, 3:]
sky = s[:, 1, :, 3:]
oldsky = read("../191-cloud/b0").reshape(-1, 2, 8)[:, :, 5:]
base = b[0, :, :, 5:]
F = B - sky
assert np.all(D1 >= 0) and np.all(sky >= 0)
mu = np.linspace(0, 1, 100001)
iso = 2 / 3 + (1 + k) / 6
print("iso", iso, np.trapezoid(2 * mu**2 * (1 + (1 + k) * (1 - mu)), mu))
assert abs(iso - np.trapezoid(2 * mu**2 * (1 + (1 + k) * (1 - mu)), mu)) < 1e-9
print(
    "ratios",
    np.percentile(sky / oldsky, [0, 50, 100]),
    np.percentile(F / (base - oldsky), [0, 50, 100]),
)
P = np.stack(
    [E[0], D1[:, None, :] + base, D1[:, None, :] + iso * base, D1[:, None, :] + B]
)
err = abs(P.mean(2) - Y)
for mask in [
    test[:, None] & (np.arange(3) < 2),
    D[0] == 0,
    D[0] > 0,
    D[0] >= 0,
    (D[0] == 0) & (day != 17)[:, None],
]:
    print(mask.sum(), err[:, mask].mean(1), err[:, mask].max(1))
    for seed in range(2):
        print(abs(P[:, :, seed] - Y)[:, mask].mean(1))
print("blocked by seat")
for j in range(3):
    mask = D[0, :, j] == 0
    print(j, err[:, mask, j].mean(1))
print(
    "iso error",
    abs((B - iso * base).mean(1)).mean(),
    abs((B - iso * base).mean(1)).max(),
)
blocked = D[0] == 0
for candidate in [base, sky + base - oldsky, oldsky + F, B]:
    residual = (candidate.mean(1) - Y)[blocked]
    print("blocked MAE bias", abs(residual).mean(), residual.mean())
assert err[3, blocked].mean() > err[0, blocked].mean()
assert err[3].mean() < err[0].mean()
assert np.all(F > 0)
for seed in range(2):
    e = abs(P[:, :, seed] - Y)
    assert e[3, blocked].mean() > e[0, blocked].mean() and e[3].mean() < e[0].mean()
print("paths", 119 * 3 * 2, 119 * 3 * 2 * 65536)
