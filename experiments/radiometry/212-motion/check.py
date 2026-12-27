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
loss, x = fit(train, 4)
d = read("d100").reshape(len(day), 26, 3, 8).transpose(1, 0, 2, 3)
dt = d[:, 0, 0, 2]
assert np.array_equal(dt, sorted([*range(-60, 61, 5), 1]))
assert np.all(d[:, :, :, 2] == dt[:, None, None])
assert np.allclose(d[:, :, :, :2], a[None, :, :, :2])
assert np.allclose(d[dt == 0, :, :, 3:5], a[None, :, :, 2:4])
V = d[:, :, :, 3]
J = d[:, :, :, 4] * b[None, :, 0, 4, None]
q = r[:, 4] + x * (r[:, 5] - r[:, 4])


def evaluate(j):
    return S * q[:, 0, None] + (j + F) * q[:, 1, None]


E = evaluate(J)
ref = interp(x)
assert np.allclose(E[dt == 0], ref)


def score(name, z):
    err = abs(z - Y)
    print(
        name,
        np.round(
            [
                err[train].mean(),
                err[test].mean(),
                err[test][D[test] > 0].mean(),
                err[test][D[test] == 0].mean(),
                err[test].max(),
                abs(z - ref)[test].max(),
            ],
            3,
        ),
    )


for sec in [-60, -30, 0, 1, 30, 50, 60]:
    score(sec, E[dt == sec][0])
best = np.argmin(abs(E[:, train] - Y[train]).mean((1, 2)))
score("best " + str(dt[best]), E[best])
print("visibility changes", ((V.max(0) - V.min(0)) > 0)[test].sum())
for half in [5, 15, 30, 60]:
    m = (abs(dt) <= half) & (dt != 1)
    avg = np.trapezoid(J[m], dt[m], axis=0) / (2 * half)
    score("half " + str(half), evaluate(avg))
    if half >= 30:
        coarse = m & (dt % 10 == 0)
        delta = abs(avg - np.trapezoid(J[coarse], dt[coarse], axis=0) / (2 * half))
        print("grid diff", delta[test].mean(), delta[test].max())
diff = E[dt == 50][0] - ref
k, j = np.unravel_index(np.argmax(abs(diff) * test[:, None]), Y.shape)
print(
    "max",
    day[k],
    a[k, j, 1],
    j + 1,
    Y[k, j],
    ref[k, j],
    diff[k, j],
    V[dt == 0, k, j],
    V[dt == 50, k, j],
)
print(
    "13 event range",
    E[:, i].min(0),
    E[:, i].max(0),
    Y[i],
    V[:, i].min(0),
    V[:, i].max(0),
)
for day0 in np.unique(day[test]):
    m = day == day0
    print(
        day0,
        np.array([abs(z[m] - Y[m]).mean() for z in [ref, E[dt == 50][0], E[best]]]),
    )


# Average of two piecewise linear functions on identical time intervals.
def integrated(h):
    ix = dt % h == 0
    times = dt[ix]
    T = J[ix]
    ratios = np.array(
        [
            r[:, 4] + (r[:, 5 if sec >= 0 else 3] - r[:, 4]) * abs(sec) / 60
            for sec in times
        ]
    )
    sky = ratios[:, :, 0, None]
    sun = ratios[:, :, 1, None]

    def mid(u):
        return (u[:-1] + u[1:]) / 2

    midpoint = mid(sky) * S + mid(sun) * (mid(T) + F)
    cross = np.diff(sun, axis=0) * np.diff(T, axis=0) / 12
    exact = midpoint + cross
    pair = []
    for sign in [-1, 1]:
        z = sign / np.sqrt(12)
        pair.append(
            (mid(sky) + z * np.diff(sky, axis=0)) * S
            + (mid(sun) + z * np.diff(sun, axis=0))
            * (mid(T) + z * np.diff(T, axis=0) + F)
        )
    assert np.allclose(exact, np.mean(pair, axis=0), rtol=1e-12, atol=1e-9)
    avg = exact.mean(0)
    independent = mid(sky).mean(0) * S + mid(sun).mean(0) * (mid(T).mean(0) + F)
    print(
        "h independent mean max midpoint max",
        h,
        abs(avg - independent)[test].mean(),
        abs(avg - independent)[test].max(),
        abs(cross.mean(0))[test].max(),
    )
    return avg


fine = integrated(5)
coarse = integrated(10)
print("grid", abs(fine - coarse)[test].mean(), abs(fine - coarse)[test].max())
score("120s centered weather+motion", fine)
assert abs(E[dt == 50][0] - Y)[test].mean() > abs(ref - Y)[test].mean()
assert np.all(V[:, i, :2] == 1)
ix = dt % 30 == 0
# Trigger full time grid for all seats whenever any sampled seat is partly shaded or changes.
trigger = (np.ptp(V[ix], axis=0) > 0) | ((V[ix][0] > 0) & (V[ix][0] < 1))
active = trigger.any(1)
print("active and missed", active.sum(), (np.ptp(V, axis=0)[~active] > 0).sum())
fast = integrated(30)
adapt = np.where(active[:, None], fine, fast)
for use in [np.ones(len(day), bool), test]:
    z = abs(adapt - fine)[use]
    print(
        "adaptive count total, after, saving, mean and max diff",
        25 * use.sum(),
        5 * use.sum() + 20 * active[use].sum(),
        1 - (5 * use.sum() + 20 * active[use].sum()) / (25 * use.sum()),
        z.mean(),
        z.max(),
    )
print("worst visibility", V[dt == 0, k, j].item(), V[dt == 50, k, j].item())
saved = read("adaptive").reshape(-1, 3, 8)
expected = d[(dt[:, None] % 30 == 0) | (active[None, :] & (dt[:, None] != 1))]


def ordered(rows):
    return rows[np.lexsort(rows[:, 0, :3].T[::-1])]


print(
    "adaptive rerun max coefficient diff", abs(ordered(saved) - ordered(expected)).max()
)
assert np.allclose(ordered(saved), ordered(expected), rtol=0, atol=1e-9)
assert abs(adapt - fine).max() < 14
assert not (np.ptp(V, axis=0)[~active] > 0).any()
