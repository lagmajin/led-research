"""Eindhoven seat 2, finite solar directions. Time from host directions to host result."""

from day146 import m, d, mi, np, out, prepare, aperture
from day147_fit import solve
import cupy as cp
import time

dest = out.with_name("output156")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"
delta = float(np.median(solve()[2]) - 120)
sc, init = prepare(delta)
data = (
    np.loadtxt(root / "155-side/partial.csv", delimiter=",")
    .reshape(7, 2, 13, 6)[:, 1]
    .reshape(-1, 6)
)
p = np.array(d.eyes[1])
edge = 0.283
y = -5.037 + delta * 0.001


def cdf(u):
    x = cp.clip(u / 0.008, -1, 1)
    return (cp.arccos(-x) + x * cp.sqrt(1 - x * x)) / cp.pi


def strip(q):
    q = cp.asarray(q)
    slope = q[:, :, 0] / q[:, :, 1]
    lo = -0.008 + 0.004 * slope
    hi = edge - p[0] - (y - p[1]) * slope
    return cp.asnumpy(cp.maximum(0, cdf(hi) - cdf(lo)).mean(axis=1))


def trace(q, uv):
    e = np.tile(p, (len(uv), 1))
    e[:, [0, 2]] += uv
    w = m.visibility(sc, q.reshape(-1, 3), np.tile(e, (len(q), 1)).T.copy()).reshape(
        q.shape[:2]
    )
    return (w & (uv[:, 0] - 0.004 * q[:, :, 0] / q[:, :, 1] >= -0.008)).mean(1)


def batch(q, fn):
    return np.concatenate([fn(q[i : i + 8]) for i in range(0, len(q), 8)])


centers = np.stack([m.position(int(day), h) for day, _, h in data[:, :3]])
res = []
bench = []
for n in [256, 1024, 32768, 131072]:
    q = np.stack([m.disk(w, n) for w in centers])
    height = p[2] + (y - p[1]) * q[:, :, 2] / q[:, :, 1]
    assert height.min() - 0.008 > 10.588 and height.max() + 0.008 < 12.754
    uv = aperture(n) * 0.008
    for i, func in enumerate([strip, lambda z: trace(z, uv)]):
        if i == 1 and n < 32768:
            continue
        batch(q, func)
        for rep in range(9 if n <= 32768 else 1):
            start = time.perf_counter()
            result = batch(q, func)
            bench.append([n, i, rep, (time.perf_counter() - start) * 1000])
        print(n, i, bench[-1][-1], result.mean(), flush=True)
        res.append(result)
    del q
np.savetxt(
    dest / "area.csv",
    np.c_[data[:, 0], data[:, 2], centers, np.array(res).T],
    delimiter=",",
)
np.savetxt(dest / "bench.csv", bench, delimiter=",")
print(cp.cuda.runtime.getDeviceProperties(0)["name"], y)


# Counterexample outside the fitted edge: the sun is above or beyond the aperture.
checks = []
for h in np.arange(12, 18, 0.25):
    w = m.position(17, h)
    if w[0] >= 0 or w[1] >= 0:
        continue
    q = m.disk(w, 8192)[None, :, :]
    checks.append([h, *w, strip(q)[0], trace(q, aperture(8192) * 0.008)[0]])
np.savetxt(dest / "control.csv", checks, delimiter=",")
print(np.array(checks)[:, [0, 4, 5]])
