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
drop = w[:, 2, 2] < 0.5 * w[:, 1, 2]


sec = read("sectors")
assert np.allclose(sec[:, :2], q[:, :2])
z = sec[:, 2:].reshape(-1, 2, 8)
assert np.all(z > 0)
l, h = z[:, :, :4], z[:, :, 4:]
g = (abs(l - h) / (l + h)).max(2)
same = np.rint(q[:, 1] * 60)
base = abs(E.mean(1) - Y)
alt = abs((S + 0.25 * (D + F)).mean(1) - Y)
print("base", base[test].mean(), base[test].max())


def matched(x, mask):
    i, j = np.where((same[:, None] == same) & (drop & mask)[:, None] & (~drop & mask))
    return len(i), len(np.unique(i)), (x[i] > x[j]).sum(), np.median(x[i] / x[j])


flags = {}
for name, x in [
    ("peak", q[:, 8]),
    ("contrast", q[:, 8] / q[:, 6]),
    ("inner", g[:, 0]),
    ("outer", g[:, 1]),
]:
    print(name, matched(x, test), matched(x, test & (q[:, 3] == 1)))
    # use upper tail for gradient; lower for peak and contrast
    v = x if name in ("inner", "outer") else -x
    cuts = np.unique(v[train])
    f = v[:, None] > cuts
    idx = np.argmax(f[train & drop].mean(0) - f[train & ~drop].mean(0))
    flag = f[:, idx]
    flags[name] = flag
    e = np.where(flag[:, None], alt, base)
    print(
        cuts[idx],
        (flag & test & drop).sum(),
        (flag & test & ~drop).sum(),
        (test & drop & ~flag).sum(),
        e[test].mean(),
        e[test].max(),
        e[train].mean(),
    )
print(np.c_[day, q[:, 1], q[:, 8], g][drop])
for mask in [train, test]:
    print("raw", base[mask].mean())
# Cost-sensitive fit. Strong variation class uses single attenuation chosen by weighted median.
H = (D + F).mean(1)
assert np.all(H > 0)
target = (Y - S.mean(1)) / H


def fit(sel):
    v = target[sel].ravel()
    order = v.argsort()
    weights = H[sel].ravel()[order]
    return np.clip(v[order][np.searchsorted(weights.cumsum(), weights.sum() / 2)], 0, 1)


for x in [np.ones(len(day), bool), flags["inner"], flags["outer"]]:
    r = fit(train & x)
    e = abs(S.mean(1) + np.where(x, r, 1)[:, None] * H - Y)
    print("fit", r, e[train].mean(), e[test].mean(), e[test].max(), np.sum(train & x))

    sel = train & x
    grid = np.linspace(0, 1, 1001)
    losses = abs(S.mean(1)[sel] + grid[:, None, None] * H[sel] - Y[sel]).sum((1, 2))
    exact = e[sel].sum()
    print(
        "grid",
        grid[losses.argmin()],
        losses.min() - exact,
        1001 * H[sel].size,
        H[sel].size,
    )
    assert exact <= losses.min() + 1e-7
    if np.array_equal(x, flags["inner"]):
        assert 0.99 < r < 1 and abs(e[test].mean() - base[test].mean()) < 1
        for d in np.unique(day[test]):
            print(int(d), round(float(e[day == d].mean() - base[day == d].mean()), 3))
assert matched(g[:, 0], test)[:3] == (28, 11, 22)
assert np.where(flags["inner"][:, None], alt, base)[test].mean() > base[test].mean()
