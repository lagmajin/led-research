from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent


def read(key):
    return np.loadtxt(root / (key + ".csv"), delimiter=",")


p = read("patches").reshape(3, 9, 3, 8)
assert np.all(p[:, :, :, 4] == [1, 0, 3])
a = read("../145-disk/audit").reshape(-1, 3, 42)
idx = [
    np.flatnonzero((a[:, 0, 0] == d) & (a[:, 0, 1] == h / 10)).item()
    for d, h in p[:, 0, 0, :2]
]
s, f = read("../147-photo/width_indirect").reshape(-1, 3, 2)[idx].transpose(2, 0, 1)
y = a[idx, :, 3]
t = (read("../147-photo/width").reshape(-1, 3)[idx] + (f - s) / 50000) * a[
    idx, 0, 16, None
]
M, H, F = p[:, :, :, 5:].transpose(3, 0, 1, 2)
B = F - H


def solve(r):
    return (r * H[:, :, 1] - H[:, :, 0]) / (B[:, :, 0] - r * B[:, :, 1])


R = M[:, :, 0] / M[:, :, 1]
q = solve(R)
assert np.allclose(solve(F[:, :, 0] / F[:, :, 1]), 1)
assert np.allclose(solve(H[:, :, 0] / H[:, :, 1]), 0)
assert np.all(q > 0)


def joint(v):
    unscaled = s[:, None, :] + v[:, :, None] * t[:, None, :]
    g = y[:, None, 2] / unscaled[:, :, 2]
    return g, unscaled * g[:, :, None]


gain, est = joint(q)
assert np.allclose(est[:, :, 2], y[:, 2, None])
ratio = (y[:, 2] / (s + t)[:, 2])[:, None] * (s + t)
inv = s + np.maximum(0, (y[:, 2:] - s[:, 2:]) / t[:, 2:]) * t
models = np.stack([s + t, ratio, inv, s + q[:, :1] * t, est[:, 0]], axis=2)
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print(
        "day R q min max gain seat3-q",
        np.c_[
            p[:, 0, 0, 0],
            R[:, 0],
            q[:, 0],
            q.min(1),
            q.max(1),
            gain[:, 0],
            (y[:, 2] - s[:, 2]) / t[:, 2],
        ],
    )
    for rel in [0.9, 1.1]:
        v = solve(R / rel)
        print("relative albedo", rel, v[:, 0])
    print(
        "seat1 measured, weather, global, inverse, HDR only, joint",
        np.c_[y[:, 0], models[:, 0]],
    )
    print("seat2", np.c_[y[:, 1], models[:, 1]])
    e = abs(models[:, :2] - y[:, :2, None])
    print(
        "MAE by time, overall, max",
        np.vstack([e.mean(1), e.mean((0, 1)), e.max((0, 1))]),
    )
    pred = H + q[:, :, None] * B
    print(
        "unused patch 3 / 0 real,base,fit",
        np.c_[
            M[:, 0, 2] / M[:, 0, 1],
            F[:, 0, 2] / F[:, 0, 1],
            pred[:, 0, 2] / pred[:, 0, 1],
        ],
    )

    endpoints = np.stack([s / s[:, 2:], t / t[:, 2:]], 2)[:, :2] * y[:, 2:, None]
    lo, hi = endpoints.min(2), endpoints.max(2)
    floor = np.maximum(0, np.maximum(lo - y[:, :2], y[:, :2] - hi))
    print("feasible lx lo hi error floor", np.c_[lo, hi, floor])
    a0, a1 = endpoints.transpose(2, 0, 1)
    grid = np.linspace(0, 1, 10001)
    loss = abs(a0[:, :, None] + (a1 - a0)[:, :, None] * grid - y[:, :2, None]).mean(1)
    print("best attainable 2-seat MAE grid", loss.min(1))
    assert np.all((lo <= est[:, 0, :2]) & (est[:, 0, :2] <= hi))
    assert e.mean((0, 1))[4] < e.mean((0, 1))[0] and e.max((0, 1))[4] < e.max((0, 1))[2]
    assert solve(R / 0.9)[1, 0] < 0
    sec, v = read("visibility").T
    print("visibility", np.c_[sec, v][::4])
    print("RGB MAE", read("rgb"))
    assert floor[1, 1] > 4600 and np.all(np.diff(v) >= 0)
    assert 0.05 < v[sec == 0].item() < 0.06 and v[sec == 120].item() > 0.9
    assert np.allclose((pred[:, :, 0] / pred[:, :, 1]), R)
    print(
        "fraction required, frozen indirect",
        v[sec == 0].item()
        + (y[1, 1] - models[1, 1, 0])
        * v[sec == 0].item()
        / (read("../147-photo/width").reshape(-1, 3)[idx[1], 1] * a[idx[1], 0, 16]),
    )
