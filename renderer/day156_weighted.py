"""Photometric coefficients; freeze the spectral shape at the nearest measured sample."""

from day146 import m, d, np, out, prepare, aperture, limb, old
from day147_fit import solve

dest = out.with_name("output156")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"
delta = float(np.median(solve()[2]) - 120)
sc, _ = prepare(delta)
p = np.array(d.eyes[1])
y = -5.037 + delta * 0.001


def cdf(u):
    x = np.clip(u / 0.008, -1, 1)
    return (np.arccos(-x) + x * np.sqrt(1 - x * x)) / np.pi


cases = (
    np.loadtxt(root / "155-side/partial.csv", delimiter=",")
    .reshape(7, 2, 13, 6)[:, 1]
    .reshape(-1, 6)
)
timing = np.loadtxt(root / "151-aperture/sweep.csv", delimiter=",")
extra = []
for day in np.unique(cases[:, 0]):
    a = timing[(timing[:, 0] == day) & (timing[:, 2] == 0) & (timing[:, 3] == 0)]
    mid = a[np.argmin(abs(a[:, 5] - 0.5))]
    extra.append([day, 0, mid[1], 0, 0, 0])
cases = np.vstack([cases, extra])
rows = []
for n in [1024, 32768]:
    uv = aperture(n) * 0.008
    eye = np.tile(p, (n, 1))
    eye[:, [0, 2]] += uv
    L = limb(n)
    for day, _, h, *rest in cases:
        day = int(day)
        q = m.disk(m.position(day, h), n)
        height = p[2] + (y - p[1]) * q[:, 2] / q[:, 1]
        if not (
            height.min() - 0.008 > 10.588
            and height.max() + 0.008 < 12.754
            and np.all(q[:, :2] < 0)
            and np.max(np.abs(0.004 * q[:, 2] / q[:, 1])) + 0.008 < 0.024
        ):
            raise ValueError("Outside seat-2 edge model. Use scene intersection.")
        h0 = round(h * 10) / 10
        sp = m.source(day, h0)[1]
        if old.W @ sp < 1e-7:
            sp = d.atmosphere(d.nm, m.position(day, h0)[2], 0)[0]
        weights = old.W * sp / (old.W @ sp)
        mu = abs(q[:, 0])
        grid = np.linspace(mu.min(), mu.max(), 16)
        dark = L @ np.array([m.trans(x) * weights for x in grid]).T
        g = (mu - grid[0]) / (grid[-1] - grid[0]) * 15
        i = np.clip(g.astype(int), 0, 14)
        j = np.arange(n)
        k = -q[:, 1] * (dark[j, i] * (1 + i - g) + dark[j, i + 1] * (g - i))
        slope = q[:, 0] / q[:, 1]
        lo = -0.008 + 0.004 * slope
        hi = 0.283 - p[0] - (y - p[1]) * slope
        win = m.visibility(sc, q, eye.T.copy())
        plate = uv[:, 0] >= lo
        joint = np.maximum(0, cdf(hi) - cdf(lo))
        rows.append(
            [
                day,
                h,
                n,
                (joint * k).mean(),
                (k * win * plate).mean(),
                (k * cdf(hi)).mean() * (k * (1 - cdf(lo))).mean() / k.mean(),
                (k * win).mean(),
                (k * cdf(hi)).mean(),
            ]
        )
data = np.asarray(rows).reshape(2, -1, 8)
np.savetxt(dest / "weighted.csv", data[:, :91].reshape(-1, 8), delimiter=",")
np.savetxt(dest / "recorded.csv", data[:, 91:].reshape(-1, 8), delimiter=",")
# Deliberately aim above the real window, while preserving the horizontal slope.
w = m.position(17, 16)
bad = []
for z in [0.4, 0.6, 0.8, 1.0]:
    a = np.r_[w[:2], z]
    q = m.disk(a / np.linalg.norm(a), n)
    slope = q[:, 0] / q[:, 1]
    lo = -0.008 + 0.004 * slope
    hi = 0.283 - p[0] - (y - p[1]) * slope
    win = m.visibility(sc, q, eye.T.copy())
    bad.append(
        [z, np.maximum(0, cdf(hi) - cdf(lo)).mean(), (win & (uv[:, 0] >= lo)).mean()]
    )
np.savetxt(dest / "height.csv", bad, delimiter=",")
print(bad)
