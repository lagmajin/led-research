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

q = read("../192-contrast/contrast")
assert np.allclose(q[:, :2], a[:, 0, :2]) and np.max(q[:, 2]) <= 5
train = np.isin(day, [9, 11])
test = ~train


sec = read("../193-gradient/sectors")
assert np.allclose(sec[:, :2], q[:, :2])
z = sec[:, 2:].reshape(-1, 2, 8)
assert np.all(z > 0)
l, h = z[:, :, :4], z[:, :, 4:]
g = (abs(l - h) / (l + h)).max(2)

hist = read("history").reshape(-1, 7, 5)
assert np.allclose(hist[:, :, :2], q[:, None, :2])
assert np.all(hist[:, :, 2] == np.arange(-6, 1))
assert np.allclose(hist[:, -1, 3:], w[:, 1, 2:4])
H = hist[:, :, 3:].reshape(len(day), -1)
I = np.column_stack([np.log(q[:, 8] / q[:, 6]), g])
target = 0.75 * (w[:, 2, 5] / w[:, 1, 5] - 1)


def predict(x, fit, ev, label):
    mean = x[fit].mean(0)
    sd = x[fit].std(0)
    X = (x - mean) / sd
    n = fit.sum()
    A = X[fit]
    y = label[fit]
    beta = np.linalg.solve(A.T @ A / n + np.eye(x.shape[1]), A.T @ (y - y.mean()) / n)
    return np.clip(y.mean() + X[ev] @ beta, -0.75, 1)


def calc(delta):
    return abs((E + delta[:, None, None] * (D + F)).mean(1) - Y)


models = [H[:, -2:], H, I, np.c_[H, I]]
pred = []
for design in models:
    u = np.zeros(len(day))
    u[test] = predict(design, train, test, target)
    assert np.allclose(
        u[test], predict(design, train, test, np.where(test, np.nan, target))
    )
    pred.append(u)


def report(sel, rows):
    for u in rows:
        err = calc(u)
        print(
            round(abs(u[sel] - target[sel]).mean(), 4),
            round(err[sel].mean(), 2),
            round(err[sel].max(), 2),
            [
                round(err[m].mean(), 2)
                for m in [sel[:, None] & (D[:, 0] > 0), sel[:, None] & (D[:, 0] == 0)]
            ],
        )


zero = np.zeros(len(day))
report(test, [zero, *pred, target])
loo = []
for design in models:
    u = zero.copy()
    for d in np.unique(day):
        u[day == d] = predict(design, day != d, day == d, target)
    loo.append(u)
print("LODO")
report(day > 0, [zero, *loo, target])
for d in np.unique(day):
    print(int(d), np.array([calc(u)[day == d].mean() for u in [zero, *loo, target]]))


# Training-only cross-fitted calibration
def strength(mask):
    delta = zero.copy()
    for d in np.unique(day[mask]):
        delta[day == d] = predict(models[-1], mask & (day != d), day == d, target)
    change = (D + F).mean(1)[mask] * delta[mask, None]
    keep = abs(change) > 0
    root = (Y - E.mean(1))[mask][keep] / change[keep]
    order = root.argsort()
    weight = abs(change[keep])[order]
    return np.clip(
        root[order][np.searchsorted(weight.cumsum(), weight.sum() / 2)], 0, 1
    )


alpha = strength(train)
print("alpha", alpha)
report(test, [alpha * pred[-1]])
nested = zero.copy()
for d in np.unique(day):
    k = strength(day != d)
    nested[day == d] = k * loo[-1][day == d]
    print(int(d), k)
report(day > 0, [nested])
# Day sufficient statistics for the complete feature model.
x = models[-1]
Z = np.column_stack([np.ones(len(day)), x, target])
grams = np.stack([Z[day == d].T @ Z[day == d] for d in np.unique(day)])


def cached(A, ev):
    n = A[0, 0]
    mu = A[0, 1:] / n
    cov = A[1:, 1:] / n - np.outer(mu, mu)
    sd = np.sqrt(np.diag(cov)[:-1])
    beta = np.linalg.solve(
        cov[:-1, :-1] / np.outer(sd, sd) + np.eye(len(sd)), cov[:-1, -1] / sd
    )
    return np.clip(mu[-1] + ((x[ev] - mu[:-1]) / sd) @ beta, -0.75, 1)


diff = []
for i, d in enumerate(np.unique(day)):
    for j in range(i + 1, len(grams)):
        keep = ~np.isin(day, [d, np.unique(day)[j]])
        A = grams.sum(0) - grams[i] - grams[j]
        diff.extend(abs(cached(A, ~keep) - predict(x, keep, ~keep, target)))
print(
    "pair count, rows, max",
    len(grams) * (len(grams) - 1) // 2,
    len(day) * 28,
    len(day),
    max(diff),
)
assert max(diff) < 1e-10
assert calc(pred[-1])[test].mean() > calc(zero)[test].mean()
assert calc(loo[-1]).mean() > calc(zero).mean()
assert alpha == 0 and np.all(nested == 0)
