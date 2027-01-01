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
w = read("../209-sync/weather").reshape(-1, 9, 6)
s = read("../209-sync/b100").reshape(b.shape)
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
d = read("../212-motion/d100").reshape(len(day), 26, 3, 8).transpose(1, 0, 2, 3)
dt = d[:, 0, 0, 2]
assert np.array_equal(dt, sorted([*range(-60, 61, 5), 1]))
assert np.all(d[:, :, :, 2] == dt[:, None, None])
assert np.allclose(d[:, :, :, :2], a[None, :, :, :2])
assert np.allclose(d[dt == 0, :, :, 3:5], a[None, :, :, 2:4])
V = d[:, :, :, 3]
J = d[:, :, :, 4] * b[None, :, 0, 4, None]
q = r[:, 4] + x * (r[:, 5] - r[:, 4])


def evaluate(j):
    return S * q[:, 0, None] + (j + F) * q[:, 1, None]


E = evaluate(J)
ref = interp(x)
assert np.allclose(E[dt == 0], ref)
data = read("b100").reshape(len(day), 4, 2, 8)
offset = np.array([-60, 0, 50, 60])
assert np.all(data[:, :, :, 1] == offset[:, None])
assert np.allclose(data[:, :, :, 2:5], b[:, None, :, 2:5])
assert np.all(data[:, :, :, 0] == np.arange(len(day))[:, None, None])
G = data[:, :, :, 5:].transpose(1, 0, 2, 3)
print("zero rerun max", abs(G[1] - b[:, :, 5:]).max())
delta = (G - G[1]) * q[None, :, None, 1, None]
Z = np.stack([E[dt == o][0] for o in offset])
moved = Z + delta.mean(2)
assert np.allclose(moved[1], ref)
changing = np.ptp(V, axis=0) > 0
held = np.broadcast_to(test[:, None], D.shape)
stable = held & ~changing


def stats(name, v):
    e = abs(v.mean(1))
    cross = v[:, 0] * v[:, 1]
    print(
        name,
        np.round(
            [
                e[held].mean(),
                e[held].max(),
                e[stable].mean(),
                e[stable].max(),
                np.sqrt((e[held] ** 2).mean()),
                cross[held].mean(),
                (abs(v[:, 0] - v[:, 1])[held]).mean(),
            ],
            4,
        ),
    )


for j, o in enumerate(offset):
    print(
        "seconds",
        o,
        "MAE frozen moved",
        np.round(
            [abs(Z[j, test] - Y[test]).mean(), abs(moved[j, test] - Y[test]).mean()], 3
        ),
    )
    stats("freeze", delta[j])
    print("event", moved[j, i])
for left in [0, 1]:
    f = (50 - offset[left]) / (60 - offset[left])
    err = (1 - f) * delta[left] + f * delta[3] - delta[2]
    stats("lerp " + str(offset[left]), err)
    print("interpolated MAE", abs((moved[2] + err.mean(1) - Y)[test]).mean())
print("n stable", stable.sum())
k, seat = np.unravel_index(np.argmax(abs(delta[2].mean(1)) * stable), D.shape)
print(
    "worst stable",
    day[k],
    a[k, seat, 1],
    seat + 1,
    Y[k, seat],
    V[dt == 0, k, seat],
    Z[2, k, seat],
    delta[2, k, :, seat],
)
print("direct max", abs(Z[2] - ref)[held].max())
assert abs(G[1] - b[:, :, 5:]).max() < 0.1
assert abs(delta[2].mean(1))[stable].max() > 100
assert (delta[2, k, :, seat] > 80).all()
assert abs(moved[2, test] - Y[test]).mean() > abs(ref[test] - Y[test]).mean()
for j in [1, 2]:
    factor = (offset[j] + 60) / 120
    residual = delta[0] * (1 - factor) + delta[3] * factor - delta[j]
    stats("endpoints " + str(offset[j]), residual)
    print("per seed mean abs", abs(residual.transpose(1, 0, 2)[:, held]).mean(1))
    if j == 2:
        assert np.all(
            abs(residual[test]).mean((0, 2)) < abs(delta[j, test]).mean((0, 2))
        )
    assert np.allclose(
        residual, (G[0] * (1 - factor) + G[3] * factor - G[j]) * q[:, None, 1, None]
    )
print("measures", G.shape[0] * G.shape[1] * G.shape[2], 2 * G.shape[1] * G.shape[2])
