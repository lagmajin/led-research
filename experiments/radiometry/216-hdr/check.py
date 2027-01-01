from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../208-days/d100").reshape(-1, 3, 7)
b = read("../208-days/b100").reshape(-1, 2, 8)
t = read("../146-limb/timing")
Y = np.array(
    [
        t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4:7].reshape(3)
        for d, h in a[:, 0, :2]
    ]
)
day = a[:, 0, 0]
w = read("../209-sync/weather").reshape(-1, 9, 6)
s = read("../209-sync/b100").reshape(b.shape)
assert np.allclose(s[:, :, :4], b[:, :, :4]) and not s[:, :, 4].any()
assert np.allclose(w[:, 3:6], read("../191-cloud/weather").reshape(-1, 3, 6))
assert np.allclose(w[:, 4, 4:], b[:, 0, 3:5])
D = a[:, :, 3] * b[:, 0, 4, None]
S = s[:, :, 5:].mean(1)
F = b[:, :, 5:].mean(1) - S
r = w[:, :, 4:] / w[:, 4:5, 4:]
P = (
    r[:, :, 0, None] * S[:, None, :] + r[:, :, 1, None] * (D + F)[:, None, :]
).transpose(1, 0, 2)
assert np.allclose(P[4], D + b[:, :, 5:].mean(1))
train = day <= 12
test = ~train
i = np.flatnonzero((day == 13) & (a[:, 0, 1] == 16.8)).item()


def interp(x):
    j = min(int(np.floor(x + 4)), 7)
    return P[j] + (x + 4 - j) * (P[j + 1] - P[j])


def fit(mask, radius, y=Y):
    options = []
    for j in range(4 - radius, 4 + radius):
        slope = (P[j + 1] - P[j])[mask]
        diff = (y - P[j])[mask]
        nz = slope != 0
        roots = diff[nz] / slope[nz]
        weights = abs(slope[nz])
        order = np.argsort(roots)
        k = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        x = j - 4 + (np.clip(roots[order[k]], 0, 1) if len(order) else 0)
        loss = abs(interp(x) - y)[mask].mean()
        options.append((loss, x))
    return min(options)


np.set_printoptions(precision=2, suppress=True)
_, x = fit(train, 4)
q = r[:, 4] + x * (r[:, 5] - r[:, 4])
assert (0 < x < 1) and fit(train, 4, np.where(train[:, None], Y, np.nan))[1] == x
assert len(day) == 119 and test.sum() == 63
direct = D > 0
held = np.broadcast_to(test[:, None], D.shape)
dark = held & ~direct
illuminated = held & direct


def components(d, g, h):
    assert np.allclose(d[:, :, :3], a[:, :, :3]) and np.allclose(
        d[:, :, 4:6], a[:, :, 4:6]
    )
    assert np.allclose(g[:, :, :5], b[:, :, :5]) and np.allclose(
        h[:, :, :5], s[:, :, :5]
    )
    beam = q[:, 1, None, None]
    direct0 = d[:, :, 3] * g[:, 0, 4, None]
    reflected = (g[:, :, 5:] - h[:, :, 5:]) * beam
    sky = h[:, :, 5:] * q[:, 0, None, None]
    assert reflected.min() > 0
    return np.broadcast_to(direct0[:, None, :] * beam, sky.shape), reflected, sky


old = components(a, b, s)
upper = components(
    read("d100").reshape(a.shape),
    read("b100").reshape(b.shape),
    read("b101").reshape(s.shape),
)
assert np.allclose(sum(old).mean(1), interp(x))
assert np.allclose(old[0][train], upper[0][train])
assert np.all(upper[0] <= old[0] + 1e-8)


def summary(name, pred):
    errors = abs(pred.mean(1) - Y)
    seeds = abs(pred - Y[:, None, :])
    print(
        name,
        np.round(
            [
                errors.mean(),
                errors[train].mean(),
                errors[test].mean(),
                errors[illuminated].mean(),
                errors[dark].mean(),
                errors[test].max(),
                *seeds[test].mean((0, 2)),
            ],
            3,
        ),
    )
    return errors


def median_gain(target, component, mask):
    t = component[mask]
    ratio = target[mask] / t
    order = np.argsort(ratio)
    k = np.searchsorted(t[order].cumsum(), t.sum() / 2)
    return max(0, ratio[order[k]])


def tune(paths, y):
    j, f, c = [v.mean(1) for v in paths]
    gain = median_gain(y - c, f, train[:, None] & ~direct)
    gain_d = median_gain(y - c - gain * f, j, train[:, None] & direct)
    return gain, gain_d


print("MAE all train test direct dark max seed187 seed188")
for name, paths in [("old", old), ("upper", upper)]:
    j, f, c = paths
    gain, gain_d = tune(paths, Y)
    print(name, "gains", gain, gain_d)
    assert (gain, gain_d) == tune(paths, np.where(train[:, None], Y, np.nan))
    summary(name, sum(paths))
    summary(name + " F", j + gain * f + c)
    summary(name + " F+D", gain_d * j + gain * f + c)
print("changed direct", np.sum(abs(old[0][:, 0] - upper[0][:, 0]) > 1))

# All dates use exactly the same two 6-minute offsets and the same two seeds.
frames = read("frames").reshape(len(day), 2, 7)
assert np.all(frames[:, :, 0] == np.arange(len(day))[:, None])
assert np.all(frames[:, :, 1] == day[:, None])
assert np.all(frames[:, :, 3] == [-6, 6]) and abs(frames[:, :, 4]).max() <= 5
assert np.all(frames[:, :, 2] == np.rint(a[:, 0, 1] * 60)[:, None] + frames[:, :, 3])
print(
    "frames, unique, max seconds, XXX entries",
    frames.size // 7,
    len(np.unique(frames[:, :, 6])),
    abs(frames[:, :, 4]).max(),
    frames[:, :, 5].sum(),
)


def endpoints(filename):
    z = read(filename)
    out = []
    for delta in [-6, 6]:
        g = z[
            (z[:, 1] == delta) & (z[:, 2] == 1) & (z[:, 3] == 0) & (z[:, 4] < 189)
        ].reshape(len(day), 2, 9)
        assert np.all(g[:, :, 0] == np.arange(len(day))[:, None])
        assert np.all(g[:, :, 4] == [187, 188]) and np.allclose(g[:, :, 5], 1)
        out.append(g[:, :, 6:] * q[:, 0, None, None])
    return out


def interpolate(paths, past, future, alpha, beta):
    assert min(alpha, beta) >= 0 and alpha + beta <= 1
    j, f, c = paths
    return j, f, (1 - alpha - beta) * c + alpha * past + beta * future


def calibrate(paths):
    j, f, c = paths
    gain, _ = tune(paths, Y)
    assert gain == tune(paths, np.where(train[:, None], Y, np.nan))[0]
    return j, gain * f, c


base = sum(old)
step = x / 6
print("6 min fraction", step)
for name, paths, file in [
    ("original", old, "neighbors"),
    ("extended", upper, "upper-neighbors"),
]:
    past, future = endpoints(file)
    results = {}
    for label, u, v in [
        ("past", 1, 0),
        ("future", 0, 1),
        ("previous mix", step, 0),
        ("both", step / 2, step / 2),
        ("next mix", 0, step),
    ]:
        mix = interpolate(paths, past, future, u, v)
        assert np.allclose(
            sum(mix),
            (1 - u - v) * sum(paths)
            + u * (paths[0] + paths[1] + past)
            + v * (paths[0] + paths[1] + future),
        )
        summary(name + " " + label, sum(mix))
        calibrated = calibrate(mix)
        summary(name + " " + label + " F", sum(calibrated))
        results[label] = calibrated
    if name == "extended":
        final = results["next mix"]
        both = results["both"]
        unscaled = interpolate(paths, past, future, 0, step)
        rate = tune(unscaled, Y)[0]
        assert np.allclose(final[1], rate * paths[1])
# Re-rendered sky mixtures, unscaled by the weather interpolation.
validation = read("blend").reshape(5, 3, 2, 6)
ids = validation[:, 0, 0, 0].astype(int)
assert np.all(validation[:, :, :, 0] == ids[:, None, None])
assert np.all(validation[:, :, :, 1] == np.array([0, 0.5, 1])[:, None])
assert np.all(validation[:, :, :, 2] == [187, 188])
assert len(set(ids)) == 5 and i in ids
target = validation[:, :, :, 3:] * q[ids, 0, None, None, None]
computed = np.stack(
    [results[name][2][ids] for name in ["previous mix", "both", "next mix"]], axis=1
)
blenderr = abs(target - computed)
print("GPU blend n MAE max", target.size, blenderr.mean(), blenderr.max())
assert blenderr.max() < 0.5
print("selected F gain", rate)
print("window bounds", read("../203-footprint/geometry")[2:, 2].max())
hits = read("../203-footprint/hits").reshape(-1, 2, 2, 9)
fit_rows = hits[:, 0, 0, 0].astype(int)
print("old top", hits[train[fit_rows], 1, :, 8].max() + 0.05)
assert abs(rate - 1) < 1
assert np.allclose(upper[0], final[0])
pred = sum(final)
e0 = abs(base.mean(1) - Y)
e1 = abs(pred.mean(1) - Y)
print("days: day times base final direct count direct MAEs dark MAEs")
assert np.all(np.isfinite(pred)) and np.all(pred >= 0)
assert np.allclose(base.mean(1), interp(x))
for d0 in np.unique(day):
    rows = day == d0
    print(
        int(d0),
        rows.sum(),
        np.round(
            [
                e0[rows].mean(),
                e1[rows].mean(),
                direct[rows].sum(),
                *[
                    e[rows][direct[rows]].mean() if direct[rows].any() else np.nan
                    for e in [e0, e1]
                ],
                *[e[rows][~direct[rows]].mean() for e in [e0, e1]],
            ],
            2,
        ),
    )
print("all / held / direct / dark / unchanged mask")
for mask in [
    np.ones_like(held),
    held,
    illuminated,
    dark,
    held & (abs(upper[0][:, 0] - old[0][:, 0]) < 1),
]:
    print(
        mask.sum(),
        e0[mask].mean(),
        e1[mask].mean(),
        100 * (1 - e1[mask].mean() / e0[mask].mean()),
        (e1[mask] < e0[mask]).sum(),
        np.quantile(e1[mask], [0.5, 0.95, 1]),
    )
print("13 16:48 measured old new", Y[i], base[i].mean(0), pred[i].mean(0))
# Order-average the contributions of the three changes to MAE.
from itertools import permutations

effects = np.zeros((3, *Y.shape))
for order in permutations(range(3)):
    total = base.mean(1)
    for k in order:
        after = total + (final[k] - old[k]).mean(1)
        effects[k] += (abs(after - Y) - abs(total - Y)) / 6
        total = after
assert np.allclose(effects.sum(0), e1 - e0, atol=1e-8)
for m in [held, illuminated, dark]:
    print("D F S contributions", effects[:, m].mean(1))


# Train on one random stream and score on the other, using only the first six dates.
for train_seed in (0, 1):
    check_seed = 1 - train_seed
    gain, _ = tune(tuple(v[:, train_seed : train_seed + 1] for v in unscaled), Y)
    j, f, c = [v[:, check_seed] for v in unscaled]
    err = abs(j + gain * f + c - Y)
    print(
        "seed transfer",
        train_seed,
        gain,
        err[test].mean(),
        err[illuminated].mean(),
        err[dark].mean(),
    )
# Sensitivity of the reflected-sun gain to removing one calibration day.
j, f, c = [v.mean(1) for v in unscaled]
for excluded in np.unique(day[train]):
    mask = (train & (day != excluded))[:, None] & ~direct
    g = median_gain(Y - c, f, mask)
    residual = abs(j + g * f + c - Y)
    print(
        "drop calibration day",
        excluded,
        g,
        residual[test].mean(),
        residual[illuminated].mean(),
        residual[dark].mean(),
    )
print("seat, held MAE old new, bias old new")
for seat in range(3):
    print(
        seat + 1,
        np.round(
            [
                e0[test, seat].mean(),
                e1[test, seat].mean(),
                (base.mean(1) - Y)[test, seat].mean(),
                (pred.mean(1) - Y)[test, seat].mean(),
            ],
            2,
        ),
    )
print("mean component changes in lux")
for mask in [held, illuminated, dark]:
    print(
        np.round([(v.mean(1) - u.mean(1))[mask].mean() for v, u in zip(final, old)], 3)
    )
print("isolate gain and sky interpolation at fixed extended geometry")
summary("upper no F adjustment", sum(unscaled))
summary("upper now same F adjustment", upper[0] + rate * upper[1] + upper[2])
print("held maximum error location")
for z in (e0, e1):
    k, l = np.unravel_index(np.argmax(z * held), z.shape)
    print(day[k], round(a[k, 0, 1] * 60), l + 1, z[k, l])
print("changed rows")
for k, l in np.argwhere(abs(old[0][:, 0] - upper[0][:, 0]) > 1):
    print(
        day[k],
        round(a[k, 0, 1] * 60),
        l + 1,
        Y[k, l],
        base[k, :, l].mean(),
        pred[k, :, l].mean(),
    )
print(
    "sky endpoints at 13th event",
    past[i].mean(0),
    upper[2][i].mean(0),
    future[i].mean(0),
)
print(
    "sky direction spread mean max",
    abs((future - past).mean(1)).mean(),
    abs((future - past).mean(1)).max(),
)
# Endpoint interpolation can omit new renders for intermediate maps only when transfer is fixed.
print(
    "map render counts for 5 blends and 2 seeds",
    len(day) * 2 * 5,
    len(day) * 2 * 3,
)


half = unscaled[0] + (1 + rate) / 2 * unscaled[1] + unscaled[2]
eh = summary("half F (exploratory)", half)
print(
    "half gain and pct", (1 + rate) / 2, 100 * (1 - eh[test].mean() / e0[test].mean())
)
for mask in [held, illuminated, dark]:
    assert e1[mask].mean() < e0[mask].mean() and eh[mask].mean() < e0[mask].mean()
assert eh[test].mean() < e1[test].mean() and eh[dark].mean() > e1[dark].mean()
assert e1[day == 14].mean() > e0[day == 14].mean()
print("timing baseline n_sky_train", (train[:, None] & ~direct).sum())
print(
    "counts and cost", len(day), len(day) * 2 * 5 - len(day) * 2 * 3, 100 * (1 - 3 / 5)
)
for label, paths in [("extended", unscaled), ("calibrated", final)]:
    vals = sum(paths).mean(1)
    print(
        "global measured MAE by group",
        label,
        abs(vals - Y)[direct].mean(),
        abs(vals - Y)[~direct].mean(),
    )
print("global reference MAE by group", e0[direct].mean(), e0[~direct].mean())


def table():
    # rows: date, time, seat, measured, then D,F,S by model and totals (lux)
    coords = np.indices(Y.shape)
    return np.column_stack(
        [
            v.ravel()
            for v in [
                a[:, :, 0],
                np.rint(a[:, :, 1] * 60),
                coords[1] + 1,
                Y,
                *[v.mean(1) for v in old],
                *[v.mean(1) for v in final],
                base.mean(1),
                pred.mean(1),
                past.mean(1),
                upper[2].mean(1),
                future.mean(1),
                half.mean(1),
                sum(both).mean(1),
                sum(results["previous mix"]).mean(1),
                sum(upper).mean(1),
            ]
        ]
    )


if __name__ == "__main__":
    import sys

    out = Path(__file__).parent / "comparison.csv"
    if "--export" in sys.argv:
        np.savetxt(
            out,
            table(),
            delimiter=",",
            fmt="%.9f",
            header="day,minute,seat,measured,old_D,old_F,old_S,new_D,new_F,new_S,old_total,new_total,extended_sky_minus6,extended_sky_now,extended_sky_plus6,half_total,symmetric_total,previous_mix_total,upper_only_total",
        )
    assert np.allclose(read("comparison"), table(), atol=1e-8, rtol=0)
