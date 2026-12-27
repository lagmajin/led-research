from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../190-yaw/d0").reshape(-1, 3, 4)
b = read("../190-yaw/b0").reshape(-1, 2, 8)
t = read("../146-limb/timing")
y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[:, 0, :2]
    ]
)
days = a[:, 0, 0]
m = read("../197-allpaths/direct").reshape(-1, 3, 4)
bg = read("background").reshape(-1, 2, 2, 6)
assert np.all(bg[:, :, :, 0] == np.arange(len(days))[:, None, None])
assert np.all(bg[:, :, :, 1] == np.array([1, 2])[:, None])
assert np.all(bg[:, :, :, 2] == [187, 188])
direct = m[:, :, 1:] * b[:, 0, 4, None, None]
M = (
    np.concatenate([b[:, :, 5:, None], bg[:, :, :, 3:].transpose(0, 2, 3, 1)], axis=-1)
    + direct[:, None]
)
k = 0.3379763409528414
ref = read("../197-allpaths/background").reshape(-1, 2, 2, 6)[:, 0, :, 3:]
weights = np.array([1, k, -1 - k])
delta = abs((M - direct[:, None]) @ weights - ref)
print("closure", delta.mean(), delta.max())
# Bernstein coefficients of mu*f on [0,1]: 0, (1+b)/3, (2+a)/3, 1
A, B = np.meshgrid(np.arange(-20, 21) / 20, np.arange(-20, 21) / 20)
ok = 1 + B <= 2 + A
W = np.column_stack([np.ones(ok.sum()), A[ok], B[ok] - A[ok]])
identity = np.flatnonzero(np.all(W[:, 1:] == 0, axis=1)).item()
print("grid", len(W), len(W) * 714, 2 * 714)
blocked = direct[:, :, 0] == 0
assert np.allclose(M[:, :, :, 0], b[:, :, 5:] + a[:, None, :, 3] * b[:, :, 4, None])


def cv(Z, verbose):
    err = np.abs(Z @ W.T - y[:, :, None])
    result = np.zeros((4, len(days), 3))
    for day in np.unique(days):
        test = days == day
        train = ~test
        loss = err[train].sum((0, 1))
        diff = err - err[:, :, identity, None]
        weak = diff[blocked & train[:, None]].sum(0) <= 1e-8
        strict = np.all(
            [
                diff[blocked & (days == d)[:, None]].sum(0) <= 1e-8
                for d in np.unique(days[train])
            ],
            axis=0,
        )
        ids = [
            identity,
            loss.argmin(),
            np.where(weak, loss, np.inf).argmin(),
            np.where(strict, loss, np.inf).argmin(),
        ]
        assert weak[ids[2]] and strict[ids[3]]
        result[:, test] = err[test][:, :, ids].transpose(2, 0, 1)
        if verbose:
            print(
                int(day),
                W[ids[2:], 1:].ravel(),
                result[:, test][:, blocked[test]].mean(1),
            )
    for group in [blocked, ~blocked, days[:, None] > np.zeros_like(blocked)]:
        print(group.sum(), result[:, group].mean(1), result[:, group].max(1))
    return result


np.set_printoptions(precision=3)
r = cv(M.mean(1), True)
for seed in range(2):
    cv(M[:, seed], False)
assert delta.max() < 0.1 and np.array_equal(r[0], r[3])
for label, Z in [("mean", M.mean(1)), ("187", M[:, 0]), ("188", M[:, 1])]:
    X = np.stack([Z[:, :, 1] - Z[:, :, 2], Z[:, :, 2]], axis=-1)
    G = np.sign(Z[:, :, 0] - y)[:, :, None] * X
    gaps = []
    for day in np.unique(days):
        g = np.stack(
            [
                G[blocked & (days == d)[:, None]].sum(0)
                for d in np.unique(days[days != day])
            ]
        )
        assert np.all(np.linalg.norm(g, axis=1) > 0)
        angles = np.sort(np.arctan2(g[:, 1], g[:, 0]))
        gaps.append(np.rad2deg(np.diff(np.r_[angles, angles[0] + 2 * np.pi])).max())
    print(label, min(gaps), max(gaps), np.sum(np.array(gaps) < 180))
    if label == "mean":
        assert max(gaps) < 178
