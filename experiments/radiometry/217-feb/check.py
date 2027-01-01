"""Frozen March models and February holdout. No fit uses February observations."""

import sys
from pathlib import Path
import numpy as np

root = Path(__file__).parent


def read(key):
    return np.loadtxt(root / (key + ".csv"), delimiter=",")


x = 0.8347161483682816
gain = 1.2078599386827928
step = x / 6
# Replay the earlier published 357 point comparison before testing the new dates.
m = read("../216-hdr/comparison")
assert np.allclose(m[:, 10], m[:, 4:7].sum(1))
assert np.allclose(m[:, 9], (1 - step) * m[:, 13] + step * m[:, 14], atol=1e-7)
assert np.allclose(m[:, 11], m[:, 7:10].sum(1))
march = read("../216-hdr/b100").reshape(-1, 2, 8)
march_s = read("../216-hdr/b101").reshape(march.shape)
raw = read("../209-sync/weather").reshape(-1, 9, 6)
ratio = 1 + x * (raw[:, 5, 5] / raw[:, 4, 5] - 1)
assert np.allclose(
    gain * (march[:, :, 5:] - march_s[:, :, 5:]).mean(1) * ratio[:, None],
    m[:, 8].reshape(-1, 3),
    rtol=0,
    atol=1e-6,
)
w = read("weather")
days = w[:, 0].astype(int)
time = np.rint(w[:, 1] * 60).astype(int)
assert len(w) == 27 and np.all(w[:, 3] > 300)
assert np.allclose(read("spectrum"), read("../216-hdr/spectrum"))
sun = read("directions")
spa = read("spa")
assert np.allclose(sun[:, :2], w[:, :2]) and np.allclose(spa[:, :2], w[:, :2])
angle = np.degrees(np.arccos(np.clip((sun[:, 2:5] * spa[:, 2:5]).sum(1), -1, 1)))
print("angle min mean max", angle.min(), angle.mean(), angle.max())
d = np.array([read(f"d{k}").reshape(-1, 3, 7) for k in range(5)])
assert np.allclose(d[:, :, :, :2], w[None, :, None, :2])
assert np.allclose(d[[0, 1, 3, 4], :, :, 4:6], read("../216-hdr/d100")[0, 4:6])
assert np.all(d[2, :, :, 4:6] == 1)
assert np.array_equal(d[3, :, :, 2], d[4, :, :, 2])
assert np.all(d[:3, :, :, 2] == d[0, :, :, 2])
direct = d[1, :, :, 3] > 0
D = d[:, :, :, 3] * (w[:, 7] + x * (w[:, 9] - w[:, 7]))[None, :, None]
print(
    "n times, points, direct, dark", len(w), direct.size, direct.sum(), (~direct).sum()
)
print("visibility changes", np.sum(np.ptp(d[:, :, :, 2], axis=0) > 0))


def transport(k):
    z = read(f"b{k}").reshape(len(w), 3, 2, 6)
    assert np.all(z[:, :, :, 0] == np.arange(len(w))[:, None, None])
    assert np.all(z[:, :, :, 1] == np.arange(3)[:, None])
    assert np.all(z[:, :, :, 2] == [187, 188])
    full, sky, future = z[:, :, :, 3:].transpose(1, 0, 2, 3)
    S = 1 + x * (w[:, 8] / w[:, 6] - 1)
    F = 1 + x * (w[:, 9] / w[:, 7] - 1)
    return (
        (full - sky) * F[:, None, None],
        sky * S[:, None, None],
        future * S[:, None, None],
    )


paths = [transport(k) for k in range(4)]
assert np.allclose(paths[1][1], paths[3][1], atol=0.2)
assert np.allclose(paths[1][2], paths[3][2], atol=0.2)


def model(k, scale=gain, alpha=step):
    f, s, t = paths[min(k, 3)]
    return (
        np.broadcast_to(D[k, :, None, :], f.shape),
        scale * f,
        (1 - alpha) * s + alpha * t,
    )


cases = {
    "209": model(0, 1.0, 0.0),
    "216": model(1),
    "216 half": model(1, (1 + gain) / 2),
    "216 F1": model(1, 1.0),
    "216 time0": model(1, gain, 0.0),
    "uniform": model(2),
    "SPA": model(3),
    "seat": model(4),
    "seat half": model(4, (1 + gain) / 2),
}
obs = read("measured")
assert np.array_equal(obs[:, 0], days) and np.array_equal(obs[:, 1], time)
assert abs(obs[:, [5, 8]]).max() <= 5
Y = obs[:, 2:5]
assert np.isfinite(Y).all() and Y.min() >= 0
print(
    "frames, max skew, flagged",
    np.unique(obs[:, [7, 10]]).size,
    abs(obs[:, [5, 8]]).max(),
    obs[:, [6, 9]].sum(),
)
np.set_printoptions(precision=2, suppress=True)


def score(name, paths):
    samples = sum(paths)
    E = samples.mean(1)
    err = abs(E - Y)
    print(
        name,
        np.array(
            [
                err.mean(),
                err[direct].mean(),
                err[~direct].mean(),
                np.median(err),
                err.max(),
                (E - Y).mean(),
                *abs(samples - Y[:, None, :]).mean((0, 2)),
            ]
        ),
    )
    return E


print("MAE all direct dark median max bias seed187 seed188")
totals = {k: score(k, v) for k, v in cases.items()}
for day in np.unique(days):
    mask = days == day
    print(
        "day n direct",
        day,
        mask.sum(),
        direct[mask].sum(),
        np.array([abs(e - Y)[mask].mean() for e in totals.values()]),
    )
print("day min seat Y old fixed SPA seat")
print(
    np.c_[
        np.broadcast_to(days[:, None], Y.shape)[direct],
        np.broadcast_to(time[:, None], Y.shape)[direct],
        np.where(direct)[1] + 1,
        Y[direct],
        *[totals[k][direct] for k in ["209", "216", "SPA", "seat"]],
    ]
)
# Changes of the absolute error from replacing each component, averaged over orders.
from itertools import permutations


def effect(u, v):
    diff = np.zeros((3, *Y.shape))
    for order in permutations(range(3)):
        total = totals[u].copy()
        for k in order:
            after = total + (cases[v][k] - cases[u][k]).mean(1)
            diff[k] += (abs(after - Y) - abs(total - Y)) / 6
            total = after
    assert np.allclose(diff.sum(0), abs(totals[v] - Y) - abs(totals[u] - Y))
    return diff


for u, v in [("209", "216"), ("216", "SPA"), ("216", "seat"), ("216", "seat half")]:
    changes = effect(u, v)
    print("component change", u, v)
    for mask in [np.ones_like(direct), direct, ~direct]:
        e0 = abs(totals[u] - Y)[mask]
        e1 = abs(totals[v] - Y)[mask]
        print(
            changes[:, mask].mean(1),
            "gain pct improved",
            round(100 * (1 - e1.mean() / e0.mean()), 3),
            (e1 < e0).sum(),
        )
for k, pred in totals.items():
    diff = abs(pred - Y)
    idx, j = np.unravel_index(diff.argmax(), diff.shape)
    print("worst", k, days[idx], time[idx], j + 1, Y[idx, j], pred[idx, j])
print("March points and February times", len(m), len(Y))
coords = np.indices(Y.shape)


def stack(arrays):
    return np.column_stack([v.ravel() for v in arrays])


out = stack(
    [
        np.broadcast_to(days[:, None], Y.shape),
        np.broadcast_to(time[:, None], Y.shape),
        coords[1] + 1,
        Y,
        d[1, :, :, 2],
        d[3, :, :, 2],
        *totals.values(),
        *[v.mean(1) for k in ["216", "SPA", "seat half"] for v in cases[k]],
    ]
)
if "--export" in sys.argv:
    np.savetxt(
        root / "comparison.csv",
        out,
        delimiter=",",
        fmt="%.10f",
        header="day,minute,desk,measured,V216,VSPA,"
        + ",".join(totals)
        + ",D216,F216,S216,Dspa,Fspa,Sspa,DseatHalf,FseatHalf,SseatHalf",
    )
assert np.allclose(read("comparison"), out, atol=1e-8, rtol=0)

assert direct.sum() == 7 and np.unique(obs[:, [7, 10]]).size == 32
for mask in (direct, ~direct):
    a, b, c = [abs(totals[k] - Y)[mask].mean() for k in ("209", "216", "seat")]
    assert a > b > c
assert abs(totals["seat"] - Y)[days == 26].mean() > abs(totals["216"] - Y)[days == 26].mean()
# Reuse sky-only passes when only the solar direction changes.
ds, dt = [paths[1][i] - paths[3][i] for i in (1, 2)]
change = (1 - step - gain) * ds + step * dt
print("sky reuse max lx, calls before after", abs(change).max(), len(w)*12, len(w)*8)
assert abs(change).max() < 0.2
# Post hoc diagnostic; keep angular window calibration for direct paths only.
mixed = (cases["seat"][0], *cases["uniform"][1:])
totals["mixed"] = score("exploratory", mixed)
for day in np.unique(days):
    print("mixed day",day,abs(totals["mixed"]-Y)[days==day].mean())
