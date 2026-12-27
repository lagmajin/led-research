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
w = read("../191-cloud/weather").reshape(-1, 3, 6)
S = read("../191-cloud/b0").reshape(-1, 2, 8)
assert np.allclose(S[:, :, :5], b[:, :, :5])
F = b[:, :, 5:] - S[:, :, 5:]
S = S[:, :, 5:]
D = a[:, None, :, 3] * b[:, :, 4, None]
E = D + S + F
np.set_printoptions(precision=2, suppress=True)

q = read("contrast")
assert np.allclose(q[:, :2], a[:, 0, :2]) and np.max(q[:, 2]) <= 5
train = np.isin(day, [9, 11])
test = ~train
drop = w[:, 2, 2] < 0.5 * w[:, 1, 2]


def score(flag, sel):
    return [
        np.sum(sel & flag & drop),
        np.sum(sel & flag & ~drop),
        np.sum(sel & ~flag & drop),
    ]


def evaluate(r):
    e = abs((S + r[:, None, None] * (D + F)).mean(1) - Y)
    print(
        [
            round(float(e[m].mean()), 2)
            for m in [train, test, day == 11, day == 13, day == 17]
        ],
        round(float(e[test].max()), 2),
    )
    return e


base = evaluate(np.ones(len(day)))
evaluate(0.25 + 0.75 * w[:, 2, 5] / b[:, 0, 4])
for x in [q[:, 8] / q[:, 6], q[:, 8], q[:, 6] / w[:, 1, 3], q[:, 10] / q[:, 6]]:
    cand = np.unique(x[train])
    flags = x[:, None] <= cand
    tp = flags[train & drop].mean(0)
    fp = flags[train & ~drop].mean(0)
    cut = cand[np.argmax(tp - fp)]
    flag = x <= cut
    print(cut, score(flag, train), score(flag, test))
    evaluate(np.where(flag, 0.25, 1))
print(q[day == 11, 8])
for k in [7, 8, 9]:
    c = q[:, k] / q[:, 6]
    for cutoff in [1, 2, 3]:
        f = c <= cutoff
        print(k, cutoff, score(f, train), score(f, test))
        e = evaluate(np.where(f, 0.25, 1))
print("strictly increasing", np.all(np.diff(q[day == 11, 8]) > 0))
assert np.all(np.diff(q[day == 11, 8]) > 0)
c = q[:, 8] / q[:, 6]
idx = (day == 11) & np.isin(np.rint(q[:, 1] * 60), [960, 978])
print("11", c[idx], w[idx, 2, 2] / w[idx, 1, 2])
assert np.all(drop[idx]) and np.all(c[idx] > 10)
assert score(c <= 2, test) == [2, 0, 9]
print("selected", q[c <= 2, :4])
# Check whether any one-sided cutoff can separate the two classes.
for x in [q[:, 8], c]:
    u = x[day == 11]
    y = drop[day == 11]
    print(
        "min mistakes",
        min(np.sum((u <= v) != y) for v in u),
        min(np.sum((u >= v) != y) for v in u),
    )
    assert u[y].max() > u[~y].min() and u[~y].max() > u[y].min()
assert np.all(
    (q[:, 4] >= 40) & (q[:, 4] < 901 - 40) & (q[:, 5] >= 40) & (q[:, 5] < 676 - 40)
)
print("pixels", 901 * 676, 81**2, 100 * (1 - 81**2 / (901 * 676)))
