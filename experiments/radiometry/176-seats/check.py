from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("direct").reshape(-1, 3, 4)
b = read("background").reshape(-1, 2, 2, 7)
w = read("../173-direction/minutes")
t = read("../146-limb/timing")
assert np.allclose(a[:, :, :2], w[:, None, :2]) and np.allclose(
    b[:, :, :, :2], w[:, None, None, :2]
)
day = w[:, 0]
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in w[:, :2]
    ]
)
V, K = a[:, :, 2], a[:, :, 3]
D = w[:, 12]
np.set_printoptions(precision=3, suppress=True)
i = np.flatnonzero((day == 13) & (w[:, 1] == 16.7)).item()
print(V[i], K[i], Y[i], D[i])
print("visibility", (V == 1).sum(0), (K == 0).sum(0))


def run(B, verbose=False):
    S = B[:, 0]
    H = K + (B[:, 1] - S) / 50000
    nom = S + D[:, None] * H
    A = np.stack([S, H * 50000], axis=2)
    sub = A[:, [0, 2]]
    cond = np.linalg.cond(sub)
    sol = np.linalg.solve(sub, Y[:, [0, 2], None])[:, :, 0]
    joint = (A[:, 1] * sol).sum(1)
    pred = [nom[:, 1]]
    for j in [0, 2]:
        est = (Y[:, j] - S[:, j]) / H[:, j]
        pred.append(S[:, 1] + H[:, 1] * np.maximum(est, 0))
    # Relative residual NNLS: compare the two rays of the positive cone
    M = sub / Y[:, [0, 2], None]
    scale = M.sum(1) / (M * M).sum(1)
    j = np.argmin(((M * scale[:, None, :] - 1) ** 2).sum(1), axis=1)
    nn = np.where((sol.min(1) >= 0)[:, None], sol, np.eye(2)[j] * scale)
    bad = sol.min(1) < 0
    assert np.all((sol[bad] < 0).sum(1) == 1)
    axis = sol[bad].argmax(1)
    reduced = nn.copy()
    reduced[bad] = 0
    col = M[bad][np.arange(len(axis)), :, axis]
    reduced[bad, axis] = col.sum(1) / (col * col).sum(1)
    assert np.allclose(nn, reduced, rtol=1e-12, atol=1e-12)
    if verbose:
        print("boundary projections", 2 * len(Y), bad.sum())
    pred.extend([joint, (A[:, 1] * nn).sum(1)])
    assert np.allclose((sub @ sol[:, :, None])[:, :, 0], Y[:, [0, 2]])
    assert np.all(nn >= 0) and np.all(H > 0)
    P = np.stack(pred, axis=1)
    P = np.maximum(P, 0)
    cal = np.empty_like(P)
    for d in np.unique(day):
        test = day == d
        cal[test] = P[test] * np.median(
            Y[~test, 1, None] / np.maximum(P[~test], 1), axis=0
        )
    err = abs(cal - Y[:, 1, None])
    if not verbose:
        return err
    print(nn[i])
    print(S[i], H[i], nom[i], sol[i], cond[i], P[i], cal[i])
    print("cond", np.percentile(cond, [0, 50, 100]), sum(sol.min(1) < 0))
    print("raw", abs(P - Y[:, 1, None]).mean(0))
    for mask in [day > 0, D >= 10000, D < 10000, V[:, 1] == 1, V[:, 1] < 1, day != 13]:
        print(mask.sum(), err[mask].mean(0), err[mask].max(0))
    print(
        "daily",
        sum(err[day == d].mean(0) < err[day == d, 0].mean() for d in np.unique(day)),
    )
    return err


assert np.all(K[:, 2] == 0)
for B in b[:, :, :, 4:].transpose(2, 0, 1, 3):
    print("seed", run(B).mean(0))
e = run(b[:, :, :, 4:].mean(2), True)
hybrid = np.where(V[:, 1] < 1, e[:, 0], np.where(D >= 10000, e[:, 4], e[:, 1]))
print(
    "hybrid",
    hybrid.mean(),
    hybrid.max(),
    hybrid[i],
    sum(hybrid[day == d].mean() < e[day == d, 0].mean() for d in np.unique(day)),
)
assert (
    e[:, 4].mean() < e[:, 0].mean()
    and e[V[:, 1] < 1, 4].mean() > e[V[:, 1] < 1, 0].mean()
)
print("target neighborhood")
print(np.c_[w[:, :2], D, V, Y][(day == 13) & (w[:, 1] >= 16.5)])
