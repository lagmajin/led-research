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
s = read("../183-center/spots")
idx = s[:, 0].astype(int)
d = s[:, 1]
assert np.allclose(s[:, 1:3], w[idx, :2])
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sky_track import track

p = read("../184-track/peaks")
xy = track(s[:, :3], p)


def norm(x):
    return np.linalg.norm(x, axis=-1)


keep = []
secondary = []
for j, x in enumerate(xy):
    v = p[
        (p[:, 0] == idx[j])
        & (p[:, 1] == 0.6)
        & (norm(p[:, 2:4] - x) > 20)
        & (p[:, 4] >= 10)
    ]
    if len(v):
        keep.append(j)
        secondary.append(v[0, 2:4])
x = xy[keep]
y = np.array(secondary)
ii = idx[keep]
days = d[keep]
base = read("../184-track/meter").reshape(-1, 2, 2, 8)[keep, 1]
print(len(ii), np.unique(days))
for center in [[468, 350], [468, 350] + base[:, 0, 3:5]]:
    r = norm(x - center)
    u = (x - center) / r[:, None]
    proj = ((y - center) * u).sum(1)
    perp = norm(y - center - proj[:, None] * u)
    print(
        "radial/tangent",
        np.percentile(proj - r, [0, 50, 100]),
        np.percentile(perp, [0, 50, 100]),
    )
    out = []
    for date in np.unique(days):
        test = days == date
        tr = ~test
        q = np.polyfit(r[tr], proj[tr], 1)
        scale = r[tr] @ proj[tr] / (r[tr] @ r[tr])
        c = np.broadcast_to(center, x.shape)[test]
        preds = [
            y[tr].mean(0),
            x[test] + (y - x)[tr].mean(0),
            c + u[test] * proj[tr].mean(),
            c + (x[test] - c) * scale,
            c + u[test] * np.polyval(q, r[test])[:, None],
        ]
        out.extend(norm(np.stack([v - y[test] for v in preds], 1)))
    print("mean max", np.mean(out, 0), np.max(out, 0))
m = read("meter").reshape(-1, 4, 2, 9)
assert np.all(m[:, :, :, 0] == ii[:, None, None])
S = np.concatenate([base[:, None, :, 5:], m[:, :, :, 6:]], 1)
T = D[ii, None, None] * (K[ii, None, :] + (b[ii, 1, :, 4:] - b[ii, 0, :, 4:]) / 50000)
print("mask", m[:, :, 0, 4].min(0), m[:, :, 0, 4].max(0))
for E in [*(S + T[:, None]).transpose(2, 0, 1, 3), (S + T[:, None]).mean(2)]:
    err = abs(E - Y[ii, None])
    print("mae", err.mean((0, 2)))
print(err.mean(0))
print("change", (E - E[:, :1]).mean(0))
print("target", S[ii == 97].mean(2))
print("days", [(v, err[days == v].mean((0, 2))) for v in np.unique(days)])
assert np.all(m[:, :, :, 3] == [176, 177])
assert np.all(m[:, :, 0, 1] == [10, 18, 18, 18]) and np.all(
    m[:, :, 0, 2] == [0, 0, -10, 10]
)
assert np.all(proj > r) and np.mean(out, 0)[4] < np.mean(out, 0)[1]
assert err[:, 2, 1].mean() < err[:, 0, 1].mean() and err[:, 2].mean() > err[:, 0].mean()
rng = np.random.default_rng(185)
ctrl = []
for _ in range(1000):
    shuffled = y.copy()
    for v in np.unique(days):
        shuffled[days == v] = rng.permutation(y[days == v])
    diff = shuffled - center
    ctrl.append(np.median(norm(diff - (diff * u).sum(1)[:, None] * u)))
print("shuffle", np.percentile(ctrl, [0, 50, 100]), "observed", np.median(perp))
print("passes", len(ii) * 5 * 2, len(ii) * 4 * 2)
print("range", x.min(0), x.max(0), y.min(0), y.max(0))
