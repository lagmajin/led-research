from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[:, 0, :2]
    ]
)
day = a[:, 0, 0]
w = read("weather").reshape(-1, 3, 6)
S = read("b0").reshape(-1, 2, 8)
assert np.allclose(S[:, :, :5], b[:, :, :5])
F = b[:, :, 5:] - S[:, :, 5:]
S = S[:, :, 5:]
D = a[:, None, :, 3] * b[:, :, 4, None]
E = D + S + F
np.set_printoptions(precision=2, suppress=True)
print("weather", abs(w[:, 1, 4:] - b[:, 0, 3:5]).max(0), F.min(), D.shape)
r = (w[:, 2, 4:] / b[:, 0, 3:5] - 1) * 0.75
U = r[:, 0, None, None] * S
V = r[:, 1, None, None]
G = [read(f"d{i}").reshape(-1, 3, 4) for i in [-1, 1]]
other = [g[:, None, :, 3] * b[:, :, 4, None] + S + F for g in G]
P = np.stack([E, *other, E + V * D, E + V * (D + F), E + U, E + U + V * (D + F)])
err = abs(P.mean(2) - Y)
for sel in [day == 11, day == 9, ~np.isin(day, [9, 11]), day > 0]:
    print(sel.sum(), err[:, sel].mean((1, 2)))
    for j in [0, -1]:
        print(abs(P[j, sel] - Y[sel, None]).mean((0, 2)))
for i in np.where(day == 11)[0]:
    print(
        round(a[i, 0, 1] * 60),
        w[i, 1:, 2],
        np.array([g[i, :2, 2] for g in [G[0], a, G[1]]]).ravel(),
        err[[0, -1], i, :2].mean(1),
    )
print("stable", np.max(abs(P[1:3, :, 0] - E[:, 0]), axis=(0, 2))[day == 11])
assert np.allclose(w[:, 1, 4:], b[:, 0, 3:5])
assert np.all(w[:, :, 1] == [-1, 0, 1])
for g in G:
    assert np.allclose(g[:, :, :2], a[:, :, :2])
test = ~np.isin(day, [9, 11])
for mask in [day == 11, test]:
    assert err[4, mask].mean() < err[0, mask].mean()
    print("by seed sun only", abs(P[4, mask] - Y[mask, None]).mean((0, 2)))
for j in np.unique(day):
    print(int(j), err[[0, 4]][:, day == j].mean((1, 2)))
fresh = read("b2").reshape(-1, 2, 8)
assert np.allclose(fresh[:, :, 4, None], (1 + V) * b[:, :, 4, None])
res = abs(fresh[:, :, 5:] + a[:, None, :, 3] * fresh[:, :, 4, None] - P[4])
print("rerender", res.mean(), np.percentile(res, 95), res.max())
print("calls", len(day) * 2)
assert res.max() < 0.1
