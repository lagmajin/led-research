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

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from solar_acceptance import acceptance

theta = np.linspace(0, 5, 501)
f = acceptance(np.radians(theta))
assert np.all(np.diff(f) < 1e-10) and np.all(f[:101] == 1) and np.all(f[400:] == 0)
a = np.tan(np.radians(2.5))
r = a - np.tan(np.radians(1))
y = np.linspace(-r, r, 100001)
x = np.sqrt(np.maximum(0, r * r - y * y))
p = np.sqrt(a * a - y * y)
integ = []
for angle in theta[::10]:
    d = np.tan(np.radians(angle))
    integ.append(np.sum(np.maximum(0, np.minimum(x, p - d) + x)) / (2 * x.sum()))
print(
    "limit,half,error", np.degrees(np.arctan(a + r)), f[250], abs(f[::10] - integ).max()
)
assert np.allclose(f[::10], integ, atol=1e-6)
data = read("meter").reshape(-1, 2, 2, 8)
idx = data[:, 0, 0, 0].astype(int)
assert np.all(data[:, :, :, 1] > 100) and np.all(data[:, :, :, 3] == [176, 177])
assert np.all(data[:, :, :, 2] == np.array([0, 1])[None, :, None])
assert np.all((data[:, :, :, 4] > 0) & (data[:, :, :, 4] <= 1))
S = np.concatenate([b[idx, 0, None, :, 4:], data[:, :, :, 5:]], axis=1)
T = D[idx, None, None] * (
    K[idx, None, :] + (b[idx, 1, :, 4:] - b[idx, 0, :, 4:]) / 50000
)
E = S + T[:, None]
for values in [*E.transpose(2, 0, 1, 3), E.mean(2)]:
    err = abs(values - Y[idx, None])
    print(len(idx), err.mean((0, 2)))
print("seats", err.mean(0))
print(
    "days",
    np.unique(day[idx]),
    sum(
        err[day[idx] == d].mean((0, 2)) < err[day[idx] == d, 0].mean()
        for d in np.unique(day[idx])
    ),
)
print("excluding 13", err[day[idx] != 13].mean((0, 2)))
print("target", S[idx == 97].mean(2), data[idx == 97, :, :, 4])
print("smooth vs hard", abs(values[:, 1] - values[:, 2]).mean(0))
assert (
    err[:, 1, 1].mean() > err[:, 0, 1].mean()
    and err[:, 1, 0].mean() < err[:, 0, 0].mean()
)
print("saved", len(idx) * 6, len(idx) * 4)
