from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


s = read("../188-series/keys")
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in s[:, 1:3]
    ]
)
a = read("../188-series/direct").reshape(-1, 3, 4)
b = read("../188-series/background").reshape(-1, 2, 8)

B = b[b[:, 0, 1] == 0]
D = a[:, :, 3] * B[:, 0, 4, None]
E = np.repeat(B[:, None, :, 5:], 4, axis=1) + D[:, None, None, :]
N = np.ones((35, 4))
m = read("meter").reshape(-1, 2, 8)
i, k = m[:, 0, :2].astype(int).T
assert np.all(m[:, :, 2] == [187, 188])
E[i, k] = m[:, :, 5:] + D[i, None, :]
N[i, k] = m[:, 0, 4]
both = i[k == 3]
assert np.array_equal(both, np.arange(14, 21))
for j in i:
    if j not in both:
        h = k[i == j].item()
        E[j, 3] = E[j, h]
        N[j, 3] = N[j, h]
print(np.bincount(k), N.min(), N.max(), abs(N[:, 1] + N[:, 2] - 1 - N[:, 3]).max())
np.set_printoptions(precision=4)
P = E.mean(2)
A = abs(P - Y[:, None])
for mask in [D >= 0, D > 0, D == 0]:
    print(mask.sum(), A.transpose(0, 2, 1)[mask].mean(0))
print(A.mean(0), A[both].mean((0, 2)))
for seed in range(2):
    print(abs(E[:, :, seed] - Y[:, None]).mean((0, 2)))
for n in [np.ones_like(N), N]:
    Q = E * n[:, :, None, None]
    err = abs((Q[:, 1] + Q[:, 2] - Q[:, 0] - Q[:, 3]) / n[:, 3, None, None])[both]
    print(err.mean(), np.percentile(err, 95), err.max())
print(len(m) * 2, (k != 3).sum() * 2)
assert np.max(abs(N[:, 1] + N[:, 2] - 1 - N[:, 3])) < 1e-12
assert err.max() < 0.05
assert A[:, 2].mean() < A[:, 0].mean() and A[:, 2, 2].mean() > A[:, 0, 2].mean()
for seat in range(2):
    mask = D[:, seat] > 0
    y = Y[mask, seat]
    pred = P[mask, 0, seat]
    sun = D[mask, seat]
    print(
        "seat",
        seat + 1,
        "obs pred sun bias MAE without direct",
        y.mean(),
        pred.mean(),
        sun.mean(),
        (pred - y).mean(),
        abs(pred - sun - y).mean(),
    )
