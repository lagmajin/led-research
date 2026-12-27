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


i = np.flatnonzero((day == 13) & (w[:, 1] == 16.8)).item()
audit = read("audit").reshape(-1, 3, 8)
r = read("meters")
assert np.all(audit[:, :, 1] == [90, 180, 270])
print("missing", np.percentile(audit[:, 0, 2:4], [0, 50, 100], axis=0))
print("target", audit[i])
for days in [day == 13, day != 13, day > 0]:
    s = audit[days, :, 5:].sum(1)
    assert np.all(s[:, 0] > 0)
    v = s[:, 1:] / s[:, :1]
    print(days.sum(), v.mean(0), v.max(0), sum(v[:, 1] < v[:, 0]))
fine = r[r[:, 0] == i].reshape(3, 2, 4, 7)
F = fine[:, :, :, 4:]
print("fine", F.mean(2), "diff", (F[:, 1] - F[:, 0]).mean(1))
print("ref", abs(F[0, 0] - read("../178-skymap/fine")[:4, 5:]).max())
mask = np.arange(len(Y)) != i
alt = r[r[:, 0] != i].reshape(-1, 2, 7)
assert np.all(alt[:, :, 0] == np.flatnonzero(mask)[:, None])
for j in [0, 1]:
    base = b[mask, 0, j, 4:]
    diff = alt[:, j, 4:] - base
    total = base + D[mask, None] * (K[mask] + (b[mask, 1, j, 4:] - base) / 50000)
    print("impact", np.percentile(abs(diff), [50, 95, 100], axis=0))
    for m in [day[mask] != 13, day[mask] > 0]:
        print(
            "mae",
            abs(total - Y[mask])[m].mean(0),
            abs(total + diff - Y[mask])[m].mean(0),
        )

assert np.array_equal(fine[:, 0, 0, 1], [8, 4, 12])
assert np.all(fine[:, :, :, 3] == np.arange(178, 182))
assert np.all(alt[:, :, 3] == [176, 177])
assert abs(F[0, 0] - read("../178-skymap/fine")[:4, 5:]).max() < 0.2
assert v.mean(0)[1] < v.mean(0)[0] and v.max(0)[1] > v.max(0)[0]
assert np.all(F[1] > F[0]) and np.all(F[0] > F[2])
print("reuse", 4 * len(alt), 2 * len(alt))
print("changes", (F[1, 0] - F[2, 0]).mean(0))
