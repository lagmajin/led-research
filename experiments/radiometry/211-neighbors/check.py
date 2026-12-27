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
_, x = fit(train, 4)
q = r[:, 4] + x * (r[:, 5] - r[:, 4])
now = s[:, :, 5:]
z = read("event")
assert np.all(z[:, 0] == i)
event = z[z[:, 0] == i].reshape(3, 2, 2, 16, 9)
assert np.all(event[:, :, :, :, 4] == np.arange(187, 203))
assert np.all(event[:, 0, 0, 0, 1] == [-6, 0, 6])
assert np.all(event[:, :, 0, 0, 2] == [1, 0])
assert np.all(event[:, :, :, 0, 3] == [0, 1])
assert np.allclose(event[1, 0, 0, :2, 6:], now[i], atol=0.1)
V = event[:, :, :, :, 6:].mean(3)
print("fraction", event[:, 0, 1, 0, 5].round(5))
print("adjusted total ring", V[:, 0])
print("glass delta", V[:, 0] - V[:, 1])
print("timing glass interaction", np.diff(V[:, 0] - V[:, 1], axis=0))
print("outside", V[:, 0, 0] - V[:, 0, 1])
print(
    "split ring",
    np.array([u.mean(1) for u in np.split(event[:, 0, 1, :, 6:], 2, axis=1)]),
)


H = D[i] + F[i]
pred = q[i, 0] * V[:, 0, 0] + q[i, 1] * H
print("Y", Y[i], "pred", pred)
print("shape mix", pred[1] + (pred[2] - pred[1]) * x / 6)
print("ratio", V[:, 0, 0, 1] / V[:, 0, 0, 0])
print("ring delta share", (V[2, 0, 1] - V[1, 0, 1]) / (V[2, 0, 0] - V[1, 0, 0]))
np.set_printoptions(precision=5)
ring = event[:, 0, 1, 0, 5]
print("horizontal", ring)
assert np.allclose(event[:, :, 0, :, 5], 1)
assert np.allclose(event[:, 1, 1, 0, 5], ring)
prior = read("../210-angular/b100")
assert np.allclose(ring[1], prior[prior[:, 1] == 9, 3])
assert np.all((ring > 0) & (ring < 1))


def transfer(v):
    total, cap = v[:, 0, 0], v[:, 0, 1]
    l = cap / ring[:, None]
    o = (total - cap) / (1 - ring[:, None])
    share = (ring[2] - ring[1]) * ((l - o)[1:]).mean(0)
    shape = (l[2] - l[1]) * ring[1:].mean() + (o[2] - o[1]) * (1 - ring[1:].mean())
    assert np.allclose(share + shape, total[2] - total[1])
    print("change, share, within", total[2] - total[1], share, shape)
    print("cap share of drop", (cap[2] - cap[1]) / (total[2] - total[1]))
    assert (cap[2] - cap[1])[1] < (total[2] - total[1])[1] < 0
    glass = v[:, 0, 0] - v[:, 1, 0]
    print("window interaction", glass[2] - glass[1])
    assert glass[1, 0] < 0 < glass[2, 0]


for g in [V, *[s0.mean(3) for s0 in np.split(event[:, :, :, :, 6:], 2, axis=3)]]:
    transfer(g)
limit = max(*(V[:, 0, 0, 1] / V[:, 0, 0, 0]), H[1] / H[0])
print("limit", limit, Y[i, 1] / Y[i, 0], (Y[i, 1] - limit * Y[i, 0]) / (1 + limit))
assert limit < Y[i, 1] / Y[i, 0]
