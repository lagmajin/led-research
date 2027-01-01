"""Frozen 217 split transport applied to five unused days. No fitting."""

import sys
from pathlib import Path
import numpy as np

root = Path(__file__).parent
old = root.parent / "217-feb"
x, g = 0.8347161483682816, 1.2078599386827928
a = x / 6
np.set_printoptions(precision=3, suppress=True)


def read(name, folder=root):
    return np.loadtxt(folder / (name + ".csv"), delimiter=",")


def diagnosis():
    z = read("comparison", old)
    focus = (z[:, 0] == 26) & (z[:, 1] == 1002) & (z[:, 2] == 2)
    others = (z[:, 0] == 26) & ~focus
    row = z[focus][0]
    assert focus.sum() == 1 and row[4] == row[5] == 1
    fixed = read("d26")
    original = read("d1", old)
    spa = read("d3", old)
    assert np.allclose(fixed[:, :3], original[:, :3])
    assert np.allclose(fixed[:, 4:6], original[:, 4:6])
    assert np.allclose(z[z[:, 0] == 26, 12], z[z[:, 0] == 26, 13])
    print(
        "26 MAE before after",
        abs(z[z[:, 0] == 26][:, [7, 13]] - z[z[:, 0] == 26, 3, None]).mean(0),
    )
    e = abs(z[:, 13] - z[:, 3]) - abs(z[:, 7] - z[:, 3])
    print(
        "focus obs before after, delta, remaining sum, daily delta",
        np.r_[
            row[[3, 7, 13]],
            e[focus],
            e[others].sum(),
            (e[focus] + e[others].sum()) / 12,
        ],
    )
    # Old direction, but force the optical thickness used by seat 2.
    levels, counts = read("depth26").T
    assert counts.sum() == 8192
    assert np.allclose(levels, np.linspace(*fixed[focus, 4:6][0], 3))
    print(
        "depth levels, counts, fraction crossing pct",
        levels,
        counts,
        100 * counts[:2].sum() / counts.sum(),
    )
    beam = row[15] * fixed[focus, 3].item() / original[focus, 3].item()
    assert np.isclose(spa[focus, 3], read("d4", old)[focus, 3]).all()
    delta = np.r_[beam - row[15], row[18] - beam, row[19:21] - row[16:18]]
    print(
        "D before, old dir fixed depth, SPA, delta depth direction F S",
        np.r_[row[15], beam, row[18], delta],
    )
    assert np.isclose(-delta.sum(), e[focus]).all() and e[others].sum() < 0
    assert delta[0] < delta[1] < 0
    print("26 mixed MAE", abs(mixed217()[z[:, 0] == 26] - z[z[:, 0] == 26, 3]).mean())


def paths(folder, k):
    w = read("weather", folder)
    b = read(f"b{k}", folder).reshape(len(w), 3, 2, 6)
    assert np.all(b[:, :, :, 0] == np.arange(len(w))[:, None, None])
    assert np.all(b[:, :, :, 1] == np.arange(3)[:, None])
    assert np.all(b[:, :, :, 2] == [187, 188])
    full, sky, later = b[:, :, :, 3:].transpose(1, 0, 2, 3)
    F = g * (full - sky) * (1 + x * (w[:, 9] / w[:, 7] - 1))[:, None, None]
    S = ((1 - a) * sky + a * later) * (1 + x * (w[:, 8] / w[:, 6] - 1))[:, None, None]
    return F, S


def direct(folder, k):
    w = read("weather", folder)
    d = read(f"d{k}", folder).reshape(len(w), 3, 7)
    assert np.allclose(d[:, :, :2], w[:, None, :2])
    if k != 2:
        assert np.allclose(d[:, :, 4:6], read("d1", old)[0, 4:6])
    else:
        assert np.all(d[:, :, 4:6] == 1)
    return d[:, :, 3][:, None, :] * (w[:, 7] + x * (w[:, 9] - w[:, 7]))[:, None, None]


def mixed217():
    pred = (direct(old, 4) + sum(paths(old, 2))).mean(1).ravel()
    assert abs(abs(pred - read("comparison", old)[:, 3]).mean() - 524.94) < 0.005
    return pred


diagnosis()
if "--diagnose" in sys.argv:
    sys.exit()

w = read("weather")
obs = read("measured")
day = w[:, 0]
assert np.array_equal(np.unique(day), [5, 12, 14, 18, 19])
assert len(w) == 20 and (w[:, 3] > 300).all()
assert np.array_equal(obs[:, 0], day) and np.array_equal(
    obs[:, 1], np.rint(w[:, 1] * 60)
)
assert abs(obs[:, [5, 8]]).max() <= 5 and np.unique(obs[:, [7, 10]]).size == 32
assert np.allclose(read("spectrum"), read("spectrum", old))
Y = obs[:, 2:5]
assert np.isfinite(Y).all() and Y.min() >= 0
D1, D2, D4 = [direct(root, k) for k in (1, 2, 4)]
P1, P2, P3 = [paths(root, k) for k in (1, 2, 3)]
cases = {"216": (D1, *P1), "seat": (D4, *P3), "uniform": (D2, *P2), "split": (D4, *P2)}
lit = D1[:, 0, :] > 0
assert lit.sum() == 2
results = []
print(
    "n, lit, max skew, XXX refs",
    Y.size,
    lit.sum(),
    abs(obs[:, [5, 8]]).max(),
    obs[:, [6, 9]].sum(),
)
print("MAE all lit unlit median max bias seed187 seed188 days")
for name, parts in cases.items():
    samples = sum(parts)
    pred = samples.mean(1)
    results.append(pred)
    e = abs(pred - Y)
    print(
        name,
        np.r_[
            e.mean(),
            e[lit].mean(),
            e[~lit].mean(),
            np.median(e),
            e.max(),
            (pred - Y).mean(),
            abs(samples - Y[:, None]).mean((0, 2)),
            [e[day == d].mean() for d in np.unique(day)],
        ],
    )
print("lit Y 216 seat uniform split", np.stack([Y, *results], axis=-1)[lit])
lit4 = D4[:, 0, :] > 0
both_off = ~(lit | lit4)
assert np.allclose(results[2][both_off], results[3][both_off])
assert np.allclose(results[3] - results[2], (D4 - D2)[:, 0, :])
assert np.allclose(results[3] - results[1], (sum(P2) - sum(P3)).mean(1))
print(
    "changed visibility day min seat D1 D4",
    np.c_[
        day[np.where(lit != lit4)[0]],
        obs[np.where(lit != lit4)[0], 1],
        np.where(lit != lit4)[1] + 1,
        D1[:, 0, :][lit != lit4],
        D4[:, 0, :][lit != lit4],
    ],
)
print(
    "both off",
    both_off.sum(),
    [round(float(abs(p - Y)[both_off].mean()), 3) for p in results],
)
errors = np.abs(np.array(results) - Y)
assert errors[3].mean() < errors[1].mean() < errors[0].mean()
assert errors[3][lit].mean() > errors[1][lit].mean()
assert all(
    errors[3][day == d].mean() < errors[1][day == d].mean() for d in np.unique(day)
)
print("vs seat pct", 100 * (1 - errors[3].mean() / errors[1].mean()))
for j in [0, 1, 2]:
    print("improved vs", j, (abs(results[-1] - Y) < abs(results[j] - Y)).sum())
out = np.column_stack(
    [
        obs[:, 0].repeat(3),
        obs[:, 1].repeat(3),
        np.tile([1, 2, 3], len(w)),
        Y.ravel(),
        lit.ravel(),
        *[v.ravel() for v in results],
        *[q.mean(1).ravel() for q in cases["split"]],
    ]
)
if "--export" in sys.argv:
    np.savetxt(
        root / "comparison.csv",
        out,
        fmt="%.10f",
        delimiter=",",
        header="day,minute,seat,Y,lit216,216,seat217,uniform,split,D,F,S",
    )
assert np.allclose(read("comparison"), out, rtol=0, atol=1e-8)
