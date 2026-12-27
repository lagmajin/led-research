from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../176-seats/direct").reshape(-1, 3, 4)
b = read("../176-seats/background").reshape(-1, 2, 2, 7)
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
from itertools import combinations

i = np.flatnonzero((day == 13) & (w[:, 1] == 16.8)).item()
q = read("direct").reshape(-1, 7, 3, 5)
z = read("background").reshape(7, 2, 2, 8)
assert np.allclose(q[:, 3, :, 4], K) and np.allclose(
    q[:, :, :, :2], w[:, None, None, :2]
)
assert np.all(q[:, :, :, 2] == np.arange(-3, 4)[None, :, None])
sky, sun = w[:, 5:].reshape(-1, 7, 2).transpose(2, 0, 1)


def predict(B, direct):
    S = B[:, 0, None, :]
    return (
        S * (sky / sky[:, 3, None])[:, :, None]
        + (direct + (B[:, 1, None, :] - S) / 50000) * sun[:, :, None]
    )


def nearest(P):

    for n in range(1, 5):
        for ids in combinations(range(len(P)), n):
            R = P[list(ids)]
            u = np.linalg.lstsq((R[1:] - R[0]).T, -R[0], rcond=1e-12)[0]
            weights = np.r_[1 - u.sum(), u]
            if min(weights) < 0:
                continue
            r = weights @ R
            if np.min((P - r) @ r) >= -1e-10:
                return np.sqrt(np.mean(r * r)), ids, weights, r
    raise AssertionError


def score(E):
    den = E / Y[:, None, :] - 1
    oracle = np.array([nearest(P)[0] for P in den])
    print("bounds", sum(oracle > 0.1), np.median(oracle), oracle.max())
    rect = np.stack([E[:, l:r].mean(1) for l in range(7) for r in range(l + 1, 8)])
    err = abs(rect - Y)
    out = np.empty_like(Y)
    for d in np.unique(day):
        test = day == d
        j = err[:, ~test].mean((1, 2)).argmin()
        out[test] = err[j, test]
    print("central,LODO", abs(E[:, 3] - Y).mean(0), out.mean(0), out.mean())
    # Independent calibration of each seat using all other days
    test = day == 13
    gain = np.median(Y[~test] / E[~test, 3], 0)
    print("gain", gain, nearest(E[i, :6] * gain / Y[i] - 1)[0])
    return oracle


B = b[:, :, :, 4:].mean(2)
score(predict(B, K[:, None]))
E = predict(B, q[:, :, :, 4])
score(E)
print(Y[i], q[i, :, :, 3], E[i])
for Z in [z[:, :, 0, 5:], z[:, :, 1, 5:], z[:, :, :, 5:].mean(2)]:
    P = (
        Z[:, 0] * (sky[i] / sky[i, 3])[:, None]
        + (q[i, :, :, 4] + (Z[:, 1] - Z[:, 0]) / 50000) * sun[i, :, None]
    )
    r = P / Y[i] - 1
    print("all,through +2,+1", nearest(r), nearest(r[:6])[0], nearest(r[:5])[0])
    ratios = P / Y[i]
    low = ratios[:-1].min(0)
    limit = (low - 1.1) / (low - ratios[-1])
    print("min +3", limit)
    assert limit.max() > 0.55 and nearest(r)[0] < 0.02
print(P)
for k in [4, 5, 6]:
    choices = [
        (np.sqrt(np.mean((P[l:r].mean(0) / Y[i] - 1) ** 2)), l - 3, r - 4)
        for l in range(k + 1)
        for r in range(l + 1, k + 2)
    ]
    print("rect", min(choices))
print("last pair", nearest(P[-2:] / Y[i] - 1))
print(
    "time offsets",
    t[(t[:, 0] == 13) & (t[:, 1] == 1008), 2:4],
    read("../175-core/sky")[i, 2],
)

weights = nearest(P[-2:] / Y[i] - 1)[2]
test = day != 13
shift = (E[test, -2:] * weights[None, :, None]).sum(1)
print("transfer", abs(E[test, 3] - Y[test]).mean(), abs(shift - Y[test]).mean())
R = E / Y[:, None, :] - 1
bound = np.sqrt(np.mean(np.maximum(0, np.maximum(R.min(1), -R.max(1))) ** 2, axis=1))
exact = np.array([nearest(r)[0] for r in R])
assert np.all(bound <= exact + 1e-9)
print("prune", sum(bound > 0.1), sum(exact > 0.1))
assert abs(shift - Y[test]).mean() > abs(E[test, 3] - Y[test]).mean()
