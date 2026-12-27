from itertools import permutations
from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../145-disk/audit").reshape(-1, 3, 42)
ex = read("../152-angular/extra")
t = read("../146-limb/timing")
keys = np.vstack([a[:, 0, :2], ex[:, :2]])
Y = np.r_[
    a[:, 1, 3],
    [t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 5].item() for d, h in ex[:, :2]],
]
D = np.r_[a[:, 0, 16], ex[:, 15]]
K = read("../172-response/fine")[:, :5]
b = np.stack(
    [
        read("../172-response/" + k).reshape(-1, 2, 16)[:, :, 3:8]
        for k in ["background", "repeat"]
    ]
)
bg = b[:, :, 0] + D[None, :, None] * (b[:, :, 1] - b[:, :, 0]) / 50000
w = read("../173-direction/minutes")
assert np.allclose(w[:, :2], keys)
sky, sun = w[:, 5:].reshape(-1, 7, 2).T
print(np.max(abs(sun[3] - D)), w.shape)
day = keys[:, 0]
strong = D >= 10000

np.set_printoptions(precision=3, suppress=True)
bits = (np.arange(8)[:, None] >> np.arange(3)) & 1


def evaluate(B):
    S = B[:, 0]
    R = (B[:, 1] - S) / 50000
    E = S + (K + R) * D[:, None]
    models = []
    limited = []
    for k, q in [(3, 0)] + [(k, q) for k in [2, 4] for q in [0.25, 0.5, 0.75, 1]]:
        delta = (sun[k] - D)[:, None]
        parts = np.stack([K * delta, R * delta, S * (sky[k] / sky[3] - 1)[:, None]])
        models.append(E + q * np.einsum("mc,cnp->mnp", bits, parts))
        # Soft limiter on increases only, anchored to the 173 split.
        scale = np.minimum(1, D / 10000)[:, None]
        limited.append(E + q * ((K + R) * np.minimum(delta, scale * delta) + parts[2]))
    limited = np.stack(limited)
    alt = np.empty(len(Y))
    models = np.stack(models)
    err = abs(models - Y[None, None, :, None])
    loss = np.empty((len(Y), 8))
    for d in np.unique(day):
        hold = day == d
        train = err[:, 7][:, ~hold].mean(1)
        u, p = np.unravel_index(train.argmin(), train.shape)
        alt[hold] = abs(limited[u, hold, p] - Y[hold])
        loss[hold] = err[u, :, :, p][:, hold].T
    phi = np.zeros((len(Y), 3))
    for order in permutations(range(3)):
        mask = 0
        for c in order:
            nxt = mask | (1 << c)
            phi[:, c] += (loss[:, mask] - loss[:, nxt]) / 6
            mask = nxt
    assert np.allclose(phi.sum(1), loss[:, 0] - loss[:, 7])
    assert np.allclose(loss[K[:, 0] == 0, 0], loss[K[:, 0] == 0, 1])
    return loss, phi, alt


loss, phi, alt = evaluate(b.mean(0))
for m in [day > 0, strong, ~strong, K[:, 0] == 0, K[:, 0] > 0]:
    print(
        alt[m].mean(),
        alt[m].max(),
        m.sum(),
        loss[m].mean(0),
        phi[m].mean(0),
        abs(phi[m]).max(0),
    )
for B in b:
    print(evaluate(B)[1].mean(0))
print("weak worst", keys[np.argmax(loss[:, 7] * (~strong))])

assert np.allclose(alt[strong], loss[strong, 7])
assert np.isclose(loss[:, 7].mean(), 1144.030, atol=0.001)
print(
    "day count",
    sum(alt[day == d].mean() < loss[day == d, 7].mean() for d in np.unique(day)),
)
print("worst weak", loss[~strong, 7].max())

assert alt[~strong].mean() < loss[~strong, 7].mean()
assert alt[K[:, 0] == 0].mean() > loss[K[:, 0] == 0, 7].mean()
print(
    "days worse",
    sum(alt[day == d].mean() > loss[day == d, 7].mean() + 1e-6 for d in np.unique(day)),
)
print("baseline", abs(bg.mean(0)[:, 0] + K[:, 0] * D - Y)[~strong].mean())
