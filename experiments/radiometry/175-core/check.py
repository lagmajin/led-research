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
h = read("sky")
assert np.allclose(h[:, :2], keys)
i = np.flatnonzero((day == 13) & np.isclose(keys[:, 1], 16.7)).item()
print(h[i], sky[:, i], sun[:, i], Y[i], abs(h[:, 2]).max())
S = b.mean(0)[:, 0]
R = (b.mean(0)[:, 1] - S) / 50000
grid = np.array([([0, 0])] + [[k, q] for k in [-1, 1] for q in [0.25, 0.5, 0.75, 1]])
mix = np.stack(
    [
        w[:, 11:13] + q * (w[:, 11 + 2 * int(k) : 13 + 2 * int(k)] - w[:, 11:13])
        for k, q in grid
    ]
)
E = S * (mix[:, :, 0] / sky[3])[:, :, None] + (K + R) * mix[:, :, 1, None]
rank = np.argsort(abs(h[:, 3:, None] - h[:, 3:].T), axis=2, kind="stable")


def evaluate(valid):
    res = np.zeros((len(Y), 10))
    for d in np.unique(day[valid]):
        train = (day != d) & valid
        test = day == d
        u, p = np.unravel_index(
            abs(E[:, train] - Y[train, None]).mean(1).argmin(), (9, 5)
        )
        res[test, :2] = np.c_[E[0, test, p], E[u, test, p]]
        if d == 13 and valid[i]:
            print(grid[u], p, mix[u, i], E[u, i, p])
        for j in range(3, 10):
            order = rank[test, j - 3]
            near = order[train[order]].reshape(test.sum(), train.sum())[:, :5]
            assert np.array_equal(
                near,
                np.argsort(
                    np.where(train, abs(h[test, j, None] - h[:, j]), np.inf),
                    axis=1,
                    kind="stable",
                )[:, :5],
            )
            limit = np.zeros(len(Y))
            limit[test] = np.median(D[near], axis=1)
            # permit a rise only when the nearest HDRs support the mixed level
            use = (mix[u, :, 1] <= sun[3]) | (mix[u, :, 1] <= limit)
            res[test, j - 1] = np.where(use, E[u, :, p], E[0, :, p])[test]
            if d == 13 and valid[i]:
                print(j, limit[i], use[i])
        res[test, -1] = np.where(mix[u, :, 1] <= sun[3], E[u, :, p], E[0, :, p])[test]
    err = abs(res - Y[:, None])
    if valid[i]:
        print(res[i])
    for m in [day > 0, strong, ~strong]:
        print(err[m & valid].mean(0), err[m & valid].max(0))
    return err


for valid in [day > 0, day != 13]:
    err = evaluate(valid)
    z = np.where(strong[:, None], err[:, 1, None], err)
    print("weak only", valid.sum(), z[valid].mean(0))
    print("weak cases", sum(valid & ~strong))
    if valid[i]:
        print("target", err[i])
        assert np.isclose(err[:, 1].mean(), 1144.030, atol=0.001)
        assert err[i, 2] < 40 and err[:, 2].mean() > err[:, 1].mean()
assert z[valid, 2].mean() < z[valid, 1].mean()
assert np.allclose(mix[0, :, 1], D)
