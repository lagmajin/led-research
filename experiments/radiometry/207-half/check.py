from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
hits = read("../203-footprint/hits").reshape(-1, 2, 2, 9)
t = read("../146-limb/timing")
sel = hits[:, 0, 0, 0].astype(int)
days = a[:, 0, 0]
Y = np.array(
    [
        t[(t[:, 0] == day) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for day, h in a[:, 0, :2]
    ]
)

D, B, S, K = [], [], [], []
for prefix, key, pct in [
    ("../206-split/", "1", 0),
    ("", "mid", 50),
    ("../205-depth/", "50", 100),
]:
    d = read(prefix + "d" + key).reshape(-1, 3, 7)
    g = read(prefix + "b" + key).reshape(-1, 2, 8)
    s = read("bsky" + str(pct)).reshape(g.shape)
    assert np.allclose(g[:, :, :5], b[:, :, :5]) and np.allclose(
        d[:, :, :3], a[:, :, :3]
    )
    assert np.allclose(s[:, :, :4], g[:, :, :4]) and not s[:, :, 4].any()
    K.append(d[:, :, 4:6])
    D.append(d[:, :, 3] * g[:, 0, 4, None])
    B.append(g[:, :, 5:])
    S.append(s[:, :, 5:])
assert np.allclose(2 * K[1], K[0] + K[2]) and np.all(K[2][:, :, 1] >= 1)
D, B, S = map(np.array, (D, B, S))
P = D[:, :, None, :] + B
E = P.mean(2)
S = S.mean(2)
F = B.mean(2) - S
dark = D[0] == 0
assert np.all((D == 0) == dark)
stable = np.isin(np.arange(len(days)), sel)[:, None] & (np.arange(3) < 2)
np.set_printoptions(precision=5, suppress=True)
err = abs(E - Y)
print("n", len(days), len(set(days)), dark.sum(), stable.sum(), F.min())
for mask in [np.ones_like(dark), ~dark, stable, dark]:
    print(
        "MAE max seeds",
        err[:, mask].mean(1),
        err[:, mask].max(1),
        abs(P - Y[None, :, None, :]).transpose(0, 2, 1, 3)[:, :, mask].mean(2),
    )
r = E[0] - Y
for i in [1, 2]:
    q, f = S[i] - S[0], F[i] - F[0]
    u = (abs(r + q) - abs(r) + abs(r + q + f) - abs(r + f)) / 2
    v = (abs(r + f) - abs(r) + abs(r + q + f) - abs(r + q)) / 2
    assert np.allclose((u + v)[dark], (err[i] - err[0])[dark])
    print(
        "sky reflected delta and MAE", np.array([x[dark].mean() for x in [q, f, u, v]])
    )


def gm(x):
    assert x.min() >= 0
    return np.sqrt(x[0] * x[2])


for pred in [(E[0] + E[2]) / 2, gm(E), gm(D) + gm(B.mean(2)), gm(D) + gm(S) + gm(F)]:
    z = pred - E[1]
    print(
        "mean abs max min negative MAE",
        abs(z).mean(),
        abs(z).max(),
        z.min(),
        (z < 0).sum(),
        abs(pred - Y).mean(),
    )
assert np.all(gm(D) + gm(S) + gm(F) <= gm(E) + 1e-8)
assert np.all(gm(E) <= (E[0] + E[2]) / 2 + 1e-8)
assert np.all(gm(D) + gm(S) + gm(F) >= E[1])
assert err[1, dark].mean() < min(err[0, dark].mean(), err[2, dark].mean())
assert err[1, ~dark].mean() > err[2, ~dark].mean()
print("meter values", B[1].size)
