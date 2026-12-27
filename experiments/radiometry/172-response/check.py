from pathlib import Path
import numpy as np


def read(k):
    return np.loadtxt(Path(__file__).parent / (k + ".csv"), delimiter=",")


a = read("../145-disk/audit").reshape(-1, 3, 42)
ex = read("../152-angular/extra")
t = read("../146-limb/timing")
keys = np.vstack([a[:, 0, :2], ex[:, :2]])
Y = np.r_[
    a[:, 1, 3],
    [t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 5].item() for d, h in ex[:, :2]],
]
D = np.r_[a[:, 0, 16], ex[:, 15]]

K = read("direct")
ref = read("../171-yaw/direct").reshape(-1, 6, 7)[:, 0]
assert np.allclose(K[:, 0], ref[:, 2]) and np.allclose(K[:, 4], ref[:, 3])


def background(k):
    b = read(k).reshape(-1, 2, 16)
    assert np.all(b[:, :, :2] == keys[:, None, :]) and np.all(b[:, :, 2] == [0, 50000])
    return b[:, 0, 3:] + D[:, None] * (b[:, 1, 3:] - b[:, 0, 3:]) / 50000


train = (keys[:, 0] == 17) & (keys[:, 1] >= 15.9) & (keys[:, 1] <= 16.5)
test = keys[:, 0] != 17
weak = test & (D < 10000)
strong = test & ~weak
bg = np.stack([background(k) for k in ("background", "repeat")])
direct = D[:, None] * K
E = bg.mean(0) + direct
error = abs(E - Y[:, None])
np.set_printoptions(precision=3, suppress=True)
print("train, test, weak, strong, max")
print(
    np.c_[*[error[m].mean(0) for m in [train, test, weak, strong]], error[test].max(0)]
)
best = [np.square(error[train, i : i + 4]).mean(0).argmin() + i for i in [1, 5, 9]]
print("best", best)
for j in best:
    print(
        "wins",
        sum(
            error[keys[:, 0] == d, j].mean() < error[keys[:, 0] == d, 0].mean()
            for d in np.unique(keys[test, 0])
        ),
    )
for arr in [direct, bg.mean(0), E]:
    delta = abs(arr[:, 5:9] - arr[:, 9:13])
    print(
        "angle-only difference mean max by depth",
        delta[test].mean(0),
        delta[test].max(0),
    )
j = best[1]
print("worst", keys[test][abs(direct[test, j] - direct[test, j + 4]).argmax()])
print("seed delta", abs(bg[0, test] - bg[1, test]).mean(0))
b = read("../171-yaw/background")[: len(keys)]
control = b[:, 3] + (b[:, 4] - b[:, 3]) * D / 50000
print(
    "control diff mean abs mean max",
    np.mean(E[:, 0] - direct[:, 0] - control),
    np.mean(abs(E[:, 0] - direct[:, 0] - control)),
    np.max(abs(E[:, 0] - direct[:, 0] - control)),
)
print("test by seed", abs(bg[:, test] + direct[test] - Y[test, None]).mean(1))
fine = read("fine")
full = ref[:, 1] == 1
mask = test & full
delta = (fine[:, 7] - fine[:, 11]) * D
err = abs(fine[:, 7] - K[:, 7]) * D
print(
    "fine worst n, delta, convergence mean max",
    keys[test][abs(delta[test]).argmax()],
    abs(delta[test]).max(),
    err[test].mean(),
    err[test].max(),
)
print("partial and full max", abs(delta[test & ~full]).max(), abs(delta[mask]).max())
print(
    "test mean max error with fine direct",
    abs(bg.mean(0)[test] + fine[test] * D[test, None] - Y[test, None]).mean(0),
)
assert np.array_equal(best, [3, 7, 11])
assert abs(delta[test]).max() > 10 * err[test].max()
assert np.all(error[weak][:, best].mean(0) > error[weak, 0].mean())
assert np.all(error[strong][:, best].mean(0) < error[strong, 0].mean())
assert np.all((K >= 0) & (K <= K[:, :1] + 1e-12))
i = np.flatnonzero((keys[:, 0] == 13) & (keys[:, 1] == 15.9)).item()
print(
    "13th visibility, DNI lux, direct base, exact, product",
    ref[i, 1],
    D[i],
    fine[i, [0, 7, 11]] * D[i],
)
print("baseline vs prior", abs(control[test] + direct[test, 0] - Y[test]).mean())
