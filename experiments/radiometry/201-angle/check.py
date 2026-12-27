from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
i = np.flatnonzero(a[:, 1, 2] == 1)
d = a[i, 1, 0]
mins = np.rint(a[i, 1, 1] * 60)
t = read("../146-limb/timing")
y = np.array(
    [t[(t[:, 0] == day) & (t[:, 1] == h), 5].item() for day, h in zip(d, mins)]
)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
D = read("../197-allpaths/direct").reshape(-1, 3, 4)[i, 1, 1:] * b[i, 0, 4, None]
assert np.all(D[:, 0] > 0)
angle = np.degrees(np.arccos(1 - D[:, 1] / D[:, 0]))
bound = np.degrees(np.arccos(1 - 0.7 / 1.35))
w = read("../191-cloud/weather").reshape(-1, 3, 6)[i]
stable = np.max(abs(w[:, :, 2] / w[:, 1, 2, None] - 1), 1) <= 0.1
ref = d == 11
distance = abs(angle[:, None] - angle[ref])
nearest = distance.min(1)
sel = (~ref) & stable & (nearest <= 1)
print("times", len(i), sel.sum(), np.unique(d[sel]))
s = read("split").reshape(-1, 2, 3, 4, 6)
assert np.all(s[:, :, :, :, 0] == i[:, None, None, None])
assert np.all(s[..., 1] == np.array([1, 0])[:, None, None])
assert np.all(s[..., 2] == np.arange(3)[:, None])
assert np.all(s[..., 3] == np.arange(2011, 2015)) and np.all(s[..., 4] == 524288)


def compare(z):
    sky = z[:, 1]
    refl = z[:, 0] - sky
    path = np.stack([D, refl, sky], 1)
    delta = path @ np.array([0, 0.7, -1.35])
    e = path[:, :, 0].sum(1) - y
    return e, delta, abs(e + delta.sum(1)) - abs(e)


np.set_printoptions(precision=2, suppress=True)
z = s[..., 5]
e, change, loss = compare(z.mean(3))
print(np.c_[d, mins, angle, nearest, stable, e, change, loss])


def table(mask):
    for side in [angle < bound, angle >= bound]:
        v = mask & side
        if not v.any():
            continue
        print(
            v.sum(),
            (e[v] > 0).sum(),
            (loss[v] > 0).sum(),
            change[v].mean(0),
            abs(e[v]).mean(),
            abs(e[v]).mean() + loss[v].mean(),
            loss[v].mean(),
            loss[v].min(),
            loss[v].max(),
        )


for mask in [ref, sel, ~ref & ~stable & (nearest <= 1)]:
    table(mask)
for j in range(4):
    l = compare(z[:, :, :, j])[2]
    print(j, [l[sel & side].mean() for side in [angle < bound, angle >= bound]])
print("selected days", np.unique(d[sel], return_counts=True))
assert np.all(e[sel] > 0)
for side in [angle < bound, angle >= bound]:
    v = sel & side
    print(
        "D-only excess", np.sum(D[v, 0] > y[v]), np.mean(np.maximum(D[v, 0] - y[v], 0))
    )
for tol in [0.5, 0.75, 1.0, 1.5]:
    keep = (~ref) & stable & (nearest <= tol)
    print(
        "match",
        tol,
        [
            (int((keep & side).sum()), float(loss[keep & side].mean()))
            for side in [angle < bound, angle >= bound]
        ],
    )
# Diagnostic one-parameter nonnegative attenuation on all light paths.
X = D + z[:, 0].mean(2)
c = np.zeros(len(d))
for day in np.unique(d[sel]):
    train = sel & (d != day)
    wgt = X[train, 1]
    order = (e[train] / wgt).argsort()
    j = order[np.searchsorted(wgt[order].cumsum(), wgt.sum() / 2)]
    c[d == day] = np.clip(e[train][j] / wgt[j], 0, 1)
    print(int(day), c[d == day][0])
for mask in [sel, sel & (angle < bound), sel & (angle >= bound)]:
    fit = abs(e - X[:, 1] * c)
    print("atten", mask.sum(), abs(e[mask]).mean(), fit[mask].mean(), fit[mask].max())
# Independent render seeds, all dates. Training uses only selected full-sun records.
allbg = read("../199-seats/background").reshape(-1, 3, 2, 6)[:, :, :, 4].mean(2)
allD = read("../197-allpaths/direct").reshape(-1, 3, 4)[:, 1, 1:] * b[:, 0, 4, None]
allX = allbg + allD
days = a[:, 1, 0]
allY = np.array(
    [
        t[(t[:, 0] == day) & (t[:, 1] == round(h * 60)), 5].item()
        for day, h in a[:, 1, :2]
    ]
)
coeff = np.zeros(len(days))
for day in np.unique(days):
    fit = sel & (d != day)
    weights = X[fit, 1]
    ratio = e[fit] / weights
    order = np.argsort(ratio)
    value = np.clip(
        ratio[order[np.searchsorted(weights[order].cumsum(), weights.sum() / 2)]], 0, 1
    )
    coeff[days == day] = value
    grid = np.linspace(0, 1, 1001)
    assert (
        abs(e[fit] - value * weights).sum()
        <= abs(e[fit] - grid[:, None] * weights).sum(1).min() + 1e-7
    )
assert np.allclose(coeff[i[sel]], c[sel])
print("11 coefficient", coeff[days == 11][0])
r = allX[:, 0] - allY
errors = np.stack([abs(r), abs(r - coeff * allX[:, 1])])
for mask in [
    np.isin(np.arange(len(a)), i[sel]),
    days == 11,
    allD[:, 0] == 0,
    allD[:, 0] > 0,
    days > 0,
]:
    print(mask.sum(), errors[:, mask].mean(1), errors[:, mask].max(1))
assert np.all(loss[sel & (angle >= bound)] < 0)
assert (loss[sel & (angle < bound)] > 0).sum() == 7
print(
    "fit counts", len(d[sel]), sum((sel & (d != day)).sum() for day in np.unique(days))
)
# Negative control: only the solar disk is attenuated.
only = abs(r - coeff * allD[:, 1])
for mask in [allD[:, 0] == 0, allD[:, 0] > 0, days > 0]:
    print("disk-only", mask.sum(), only[mask].mean(), only[mask].max())
assert np.all(only[allD[:, 0] == 0] == errors[0, allD[:, 0] == 0])
assert errors[1, allD[:, 0] == 0].mean() > errors[0, allD[:, 0] == 0].mean()
assert errors[1, allD[:, 0] > 0].mean() < errors[0, allD[:, 0] > 0].mean()
