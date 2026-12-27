from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../208-days/d100").reshape(-1, 3, 7)
b = read("../208-days/b100").reshape(-1, 2, 8)
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[:, 0, :2]
    ]
)
day = a[:, 0, 0]
w = read("weather").reshape(-1, 9, 6)
s = read("b100").reshape(b.shape)
assert np.allclose(s[:, :, :4], b[:, :, :4]) and not s[:, :, 4].any()
assert np.allclose(w[:, 3:6], read("../191-cloud/weather").reshape(-1, 3, 6))
assert np.allclose(w[:, 4, 4:], b[:, 0, 3:5])
D = a[:, :, 3] * b[:, 0, 4, None]
S = s[:, :, 5:].mean(1)
F = b[:, :, 5:].mean(1) - S
r = w[:, :, 4:] / w[:, 4:5, 4:]
P = (
    r[:, :, 0, None] * S[:, None, :] + r[:, :, 1, None] * (D + F)[:, None, :]
).transpose(1, 0, 2)
assert np.allclose(P[4], D + b[:, :, 5:].mean(1))
train = day <= 12
test = ~train
i = np.flatnonzero((day == 13) & (a[:, 0, 1] == 16.8)).item()


def interp(x):
    j = min(int(np.floor(x + 4)), 7)
    return P[j] + (x + 4 - j) * (P[j + 1] - P[j])


def fit(mask, radius, y=Y):
    options = []
    for j in range(4 - radius, 4 + radius):
        slope = (P[j + 1] - P[j])[mask]
        diff = (y - P[j])[mask]
        nz = slope != 0
        roots = diff[nz] / slope[nz]
        weights = abs(slope[nz])
        order = np.argsort(roots)
        k = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        x = j - 4 + (np.clip(roots[order[k]], 0, 1) if len(order) else 0)
        loss = abs(interp(x) - y)[mask].mean()
        options.append((loss, x))
    return min(options)


np.set_printoptions(precision=2, suppress=True)
loss, x = fit(train, 4)
assert (loss, x) == fit(train, 4, np.where(train[:, None], Y, np.nan))
assert (
    loss
    <= min(abs(interp(v) - Y)[train].mean() for v in np.linspace(-4, 4, 801)) + 1e-7
)
print("min F", F.min(), "lag", x)
for v in [0, 0.75, 1, 2, x]:
    z = abs(interp(v) - Y)
    print(
        v,
        np.array(
            [
                z[train].mean(),
                z[test].mean(),
                z[test][D[test] > 0].mean(),
                z[test][D[test] == 0].mean(),
                z[test].max(),
            ]
        ),
        interp(v)[i],
    )
print("event Y D F S", Y[i], D[i], F[i], S[i])
print("min direct +-1", (r[i, 3:6, 1].min() * D[i]))
for radius in [1, 4]:
    for m in [
        np.arange(len(day)) == i,
        *[np.outer(np.arange(len(day)) == i, np.arange(3) == j) for j in range(3)],
    ]:
        l, h = fit(m, radius)
        print(radius, round(l, 3), round(h, 5), interp(h)[i])
for d0 in np.unique(day[test]):
    print(d0, np.array([abs(interp(v) - Y)[day == d0].mean() for v in [0, 0.75, x]]))
for j in [0, 2]:
    c = (P[:, i, 1] / P[:, i, j]).max()
    print("ratio bound", j, c, Y[i, 1] / Y[i, j], Y[i, 1] - c * Y[i, j])
print("dni", w[i, 4:, 2])
print("gain", 100 * (1 - abs(interp(x) - Y)[test].mean() / abs(P[4] - Y)[test].mean()))
for k in range(2):
    sky = s[:, k, 5:]
    refl = b[:, k, 5:] - sky
    q = r[:, 4] + x * (r[:, 5] - r[:, 4])
    z = q[:, 0, None] * sky + q[:, 1, None] * (D + refl)
    print("seed", k, abs(z - Y)[test].mean(), (sky + refl + D)[i])
    c = max(sky[i, 1] / sky[i, 0], (D[i, 1] + refl[i, 1]) / (D[i, 0] + refl[i, 0]))
    print("seed bound", c)
    assert c < Y[i, 1] / Y[i, 0]
c = max(S[i, 1] / S[i, 0], (D[i, 1] + F[i, 1]) / (D[i, 0] + F[i, 0]))
print("cone", c, Y[i, 1] - c * Y[i, 0], (Y[i, 1] - c * Y[i, 0]) / (1 + c))
assert np.all(P[:, i, 1] <= c * P[:, i, 0] + 1e-8)
assert 0 < x < 1 and Y[i, 1] > c * Y[i, 0]
assert abs(interp(x) - Y)[test].mean() < abs(P[4] - Y)[test].mean()
