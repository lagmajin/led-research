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
bg = read("../198-constrained/background").reshape(-1, 2, 2, 6)
assert np.all(bg[:, :, :, 0] == np.arange(len(days))[:, None, None])
assert np.all(bg[:, :, :, 1] == np.array([1, 2])[:, None])
assert np.all(bg[:, :, :, 2] == [187, 188])
direct = m[:, :, 1:] * b[:, 0, 4, None, None]
M = (
    np.concatenate([b[:, :, 5:, None], bg[:, :, :, 3:].transpose(0, 2, 3, 1)], axis=-1)
    + direct[:, None]
)
# Bernstein coefficients of mu*f on [0,1]: 0, (1+b)/3, (2+a)/3, 1
A, B = np.meshgrid(np.arange(-20, 21) / 20, np.arange(-20, 21) / 20)
ok = 1 + B <= 2 + A
W = np.column_stack([np.ones(ok.sum()), A[ok], B[ok] - A[ok]])
identity = np.flatnonzero(np.all(W[:, 1:] == 0, axis=1)).item()
print("grid", len(W), len(W) * 714, 2 * 714)
blocked = direct[:, :, 0] == 0
assert np.allclose(M[:, :, :, 0], b[:, :, 5:] + a[:, None, :, 3] * b[:, :, 4, None])


fresh = read("background").reshape(-1, 3, 2, 6)
assert np.all(fresh[:, :, :, 0] == np.arange(len(days))[:, None, None])
assert np.all(fresh[:, :, :, 1] == np.arange(3)[:, None])
assert np.all(fresh[:, :, :, 2] == [1991, 1992])
N = fresh[:, :, :, 3:].transpose(0, 2, 3, 1) + direct[:, None]
assert (
    np.isfinite(N).all()
    and np.all(N[:, :, :, 0] >= N[:, :, :, 1])
    and np.all(N[:, :, :, 1] >= N[:, :, :, 2])
)
dates = np.unique(days)
np.set_printoptions(precision=3, suppress=True)


def gaps(Z, seats):
    X = np.stack([Z[:, :, 1] - Z[:, :, 2], Z[:, :, 2]], axis=-1)
    G = np.sign(Z[:, :, 0] - y)[:, :, None] * X
    g = np.stack(
        [
            G[(days == d)[:, None] & blocked & np.isin(np.arange(3), seats)].sum(0)
            for d in dates
        ]
    )
    assert np.all(np.linalg.norm(g, axis=1) > 0)
    angles = np.arctan2(g[:, 1], g[:, 0])
    out = []
    for j in range(len(dates)):
        v = np.sort(np.delete(angles, j))
        out.append(np.rad2deg(np.diff(np.r_[v, v[0] + 2 * np.pi])).max())
    return np.array(out)


for Z in [M.mean(1), N[:, 0], N[:, 1], N.mean(1), (M.mean(1) + N.mean(1)) / 2]:
    gap = gaps(Z, [0, 1, 2])
    print("common", gap, (gap < 180).sum())
for seats in [[0], [1], [2], [0, 1], [0, 2], [1, 2]]:
    gap = gaps(N.mean(1), seats)
    print("seats", seats, gap.min(), gap.max(), (gap < 180).sum())


def select(Z):
    err = abs(Z @ W.T - y[:, :, None])
    loss = np.stack([err[days == d].sum(0) for d in dates])
    dark = np.stack(
        [(err * ((days == d)[:, None] & blocked)[:, :, None]).sum(0) for d in dates]
    )
    fail = dark > dark[:, :, identity, None] + 1e-8
    result = []
    for i, d in enumerate(dates):
        ok = (fail.sum(0) - fail[i]) == 0
        ids = np.where(ok, loss.sum(0) - loss[i], np.inf).argmin(1)
        assert np.all(ok[np.arange(3), ids])
        result.append(ids)
    return np.array(result)


def report(Z, ids):
    idx = ids[np.searchsorted(dates, days)]
    err = abs(np.sum(Z * W[idx], axis=2) - y)
    for mask in [blocked, ~blocked, np.ones_like(blocked)]:
        print(
            mask.sum(),
            err[mask].mean(),
            err[mask].max(),
            np.where(mask, err, 0).sum(0) / np.maximum(mask.sum(0), 1),
        )
    return err


old = select(M.mean(1))
new = select(N.mean(1))
print("changed", (old != identity).sum(0), (new != identity).sum(0))
base = report(N.mean(1), np.full_like(old, identity))
pred = report(N.mean(1), old)
report(N.mean(1), new)
for d in dates:
    sel = (days == d)[:, None] & blocked
    print(int(d), (pred - base)[sel].mean())
print("cost", len(W) * y.size * (len(dates) - 1), len(W) * y.size)
assert np.all(old == identity)
assert np.all(gaps(N.mean(1), [0, 1, 2]) < 180)
for i, j in zip(*np.where(new != identity)):
    print(
        "exception",
        dates[i],
        j + 1,
        W[new[i, j]],
        (abs(N.mean(1)[:, j] @ W[new[i, j]] - y[:, j]) - base[:, j])[
            days == dates[i]
        ].sum(),
    )
# Verify daily sums against direct candidate scans.
Z = N.mean(1)
for i, d in enumerate(dates):
    train = days != d
    loss = abs(Z[train] @ W.T - y[train, :, None])
    ok = np.ones((3, len(W)), bool)
    for t0 in dates[dates != d]:
        v = (loss * (((days[train] == t0)[:, None] & blocked[train])[:, :, None])).sum(
            0
        )
        ok &= v <= v[:, identity, None] + 1e-8
    assert np.array_equal(new[i], np.where(ok, loss.sum(0), np.inf).argmin(1))
for j in range(3):
    x = np.column_stack([Z[:, j, 1] - Z[:, j, 2], Z[:, j, 2]])
    r = Z[:, j, 0] - y[:, j]
    for i in np.where(gaps(Z, [j]) > 180)[0]:
        fit = (days != dates[i]) & blocked[:, j]
        groups = [(days == t0) & fit for t0 in dates[dates != dates[i]]]
        G = np.array([np.sign(r[g]) @ x[g] for g in groups])
        angles = np.sort(np.arctan2(G[:, 1], G[:, 0]))
        width = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        phi = angles[width.argmax()] + width.max() / 2
        direction = np.array([np.cos(phi), np.sin(phi)])
        assert np.all(G @ direction < 0)
        delta = x @ direction
        step = min(0.5, 0.5 * np.min(abs(r[fit] / delta[fit])))
        change = abs(r + step * delta) - abs(r)
        assert all(change[g].sum() < 0 for g in groups)
        print(
            "continuous",
            j + 1,
            dates[i],
            step,
            change[fit].mean(),
            change[(days == dates[i]) & blocked[:, j]].mean(),
        )
