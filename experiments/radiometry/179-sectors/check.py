from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


r = read("sector").reshape(2, 26, 4, 7)
ref = read("../178-skymap/fine").reshape(3, 4, 8)[:2, :, 5:]
full = r[:, 0, :, 4:]
S = r[:, 1:, :, 4:]
H = r[:, 1:, 0, 3]
assert np.allclose(H.sum(1), 1)
np.set_printoptions(precision=4, suppress=True)
print("closure", abs(S.sum(1) - full).max(), abs(full - ref).max())
A = S.mean(2)
delta = A[0] - A[1]
print("sum", A.sum(1))
ix = np.argsort(-np.linalg.norm(delta / A[0].sum(0), axis=1))
print(np.c_[np.arange(25), H.T, A[0], delta][ix[:7]])
print("top", ix[:3], delta[ix[:3]].sum(0) / delta.sum(0))
print("cap share", A[0, 24] / A[0].sum(0))
print("seed", np.argmax(S[0] - S[1], axis=0))
assert np.all(r[:, :, :, 2] == np.arange(178, 182)) and np.all(
    r[:, :, :, 1] == np.arange(-1, 25)[None, :, None]
)
assert abs(S.sum(1) - full).max() < 0.1 and abs(full - ref).max() < 0.15
assert (np.argmax(S[0] - S[1], axis=0) == 12).all()
c = read("control").reshape(2, 3, 4, 7)
assert np.all(c[:, :, :, 1] == np.array([-1, 12, 24])[None, :, None])
C = c[:, :, :, 4:].mean(2)
print("control", C)
for pair in [
    r[0, [0, 13, 25], :, 4:] - c[1, :, :, 4:],
    c[0, :, :, 4:] - r[1, [0, 13, 25], :, 4:],
]:
    print("paired", pair.mean(1))
t = read("../146-limb/timing")
Y = t[(t[:, 0] == 13) & (t[:, 1] == 1008), 4:7].reshape(3)
print("Y", Y)
base = A[0].sum(0)
# scale removed intensity proportionally over the complement
drop = (A[0] - H[0, :, None] * base) / (1 - H[0, :, None])
assert np.allclose(base - drop, (base - A[0]) / (1 - H[0, :, None]))
need = base - 1.1 * Y
print("candidates", np.where(np.all(drop >= need, axis=1)))
print("cap removed", base - drop[24])
print("12 loss", drop[12], need / drop[12])
print("share", A[0, 12] / base)

fine = read("../178-skymap/fine").reshape(3, 4, 8)[:, :, 5:].mean(1)
minutes = read("../173-direction/minutes")
i = np.flatnonzero((minutes[:, 0] == 13) & (minutes[:, 1] == 16.8)).item()
K = read("../176-seats/direct").reshape(-1, 3, 4)[i, :, 3]
R = fine[2] - fine[0] + K * minutes[i, 12]


def feasible(loss, eps=0.1):
    a = np.r_[0, ((1 - eps) * Y - base) / R]
    c = ((1 + eps) * Y - base) / R
    slope = loss / R
    m = np.r_[0, slope][:, None] - slope
    rhs = c - a[:, None]
    if (rhs[m == 0] < 0).any():
        return 1, 0
    lo = max(0, (rhs[m < 0] / m[m < 0]).max(initial=0))
    hi = min(1, (rhs[m > 0] / m[m > 0]).min(initial=1))
    return lo, hi


for k in [4, 12]:
    print("feasible", k, feasible(drop[k]))

assert np.all(R > 0)


def optimum(loss):
    low, high = 0, 1
    for _ in range(38):
        mid = (low + high) / 2
        l, h = feasible(loss, mid)
        if l <= h:
            high = mid
        else:
            low = mid
    return high


scores = np.array([optimum(x) for x in drop])
print("best", scores.argmin(), scores.min(), optimum(np.zeros(3)))
assert scores.min() > 0.1
for j in range(4):
    base = S[0, :, j].sum(0)
    R = (
        read("../178-skymap/fine").reshape(3, 4, 8)[2, j, 5:]
        - read("../178-skymap/fine").reshape(3, 4, 8)[0, j, 5:]
        + K * minutes[i, 12]
    )
    scores = np.array(
        [optimum(x) for x in (S[0, :, j] - H[0, :, None] * base) / (1 - H[0, :, None])]
    )
    print("seed", j, scores.argmin(), scores.min())
    assert scores.argmin() == 4 and scores.min() > 0.1
