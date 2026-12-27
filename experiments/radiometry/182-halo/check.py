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
r = read("rings").reshape(-1, 11, 6)
idx = r[:, 0, 0].astype(int)
m = read("meter").reshape(-1, 3, 2, 7)
prev = read("../181-acceptance/meter").reshape(-1, 2, 2, 8)
assert np.all(m[:, :, :, 0] == idx[:, None, None]) and np.array_equal(
    prev[:, 0, 0, 0], idx
)
assert np.all(m[:, :, :, 2] == [176, 177])
m0 = r[:, :, 3]
ceiling = np.minimum.accumulate(m0, axis=1)
assert np.allclose(ceiling, r[:, :, 5])
ratio = (ceiling * r[:, :, 2]).sum(1) / r[:, :, 4].sum(1)
assert np.all((ratio >= 0) & (ratio <= 1))
print("ratio", np.percentile(ratio, [0, 50, 100]), ratio[idx == 97])
S = np.stack(
    [
        b[idx, 0, :, 4:],
        m[:, 0, :, 4:],
        m[:, 1, :, 4:],
        prev[:, 1, :, 5:],
        m[:, 2, :, 4:],
    ],
    axis=1,
)
T = D[idx, None, None] * (
    K[idx, None, :] + (b[idx, 1, :, 4:] - b[idx, 0, :, 4:]) / 50000
)
for values in [*S.transpose(2, 0, 1, 3), S.mean(2)]:
    e = values + T.mean(1)[:, None, :]
    err = abs(e - Y[idx, None])
    print("mae", err.mean((0, 2)))
print("seats", err.mean(0))
print("other", err[day[idx] != 13].mean((0, 2)))
print("target", values[idx == 97])
d = values[:, 3] - values[:, 0]
rad = 0.5 * ((values[:, 2] - values[:, 0]) + (values[:, 3] - values[:, 1]))
fill = 0.5 * ((values[:, 1] - values[:, 0]) + (values[:, 3] - values[:, 2]))
assert np.allclose(d, rad + fill)
print("mean signed", d.mean(0), rad.mean(0), fill.mean(0))
print(
    "abs", abs(rad).mean(0), abs(fill).mean(0), abs(values[:, 3] - values[:, 4]).mean(0)
)
print("target", rad[idx == 97], fill[idx == 97])

width = read("width").reshape(-1, 4, 5)
assert np.all(width[:, :, 0] == idx[:, None]) and np.all(
    width[:, :, 1] == [6, 11, 22, 44]
)
bounds = width[:, :, 3:] / width[:, :, 2, None]
assert np.allclose(bounds[:, 1, 1], ratio)
assert np.all(bounds[:, :, 1] <= bounds[:, :, 0] + 1e-10)
assert np.all(np.diff(bounds[:, 1:], axis=1) >= -1e-10)
print("median widths", np.median(bounds, axis=0))
print("target widths", bounds[idx == 97])
print("max", bounds.max((0, 1)))
assert (
    abs(rad[:, 1]).mean() > abs(fill[:, 1]).mean()
    and err[:, 4].mean() > err[:, 0].mean()
)
print("passes", len(idx) * 5 * 2, len(idx) * 3 * 2)
assert np.array_equal(
    ceiling, np.column_stack([m0[:, :k].min(1) for k in range(1, 12)])
)
print("comparisons", sum(range(11)), 10)
