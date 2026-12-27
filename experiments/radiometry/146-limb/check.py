from pathlib import Path
import numpy as np

root = Path(__file__).parent
a = np.loadtxt(root.parent / "145-disk/audit.csv", delimiter=",")
k = np.column_stack(
    [
        np.loadtxt(root / (s + ".csv"), delimiter=",")
        for s in ["nom", "thin", "wide", "narrowFrame", "wideFrame"]
    ]
)
t = np.loadtxt(root / "timing.csv", delimiter=",")


def predict(frac=0):
    sky = (1 - frac) * a[:, 9] + frac * a[:, 10]
    sun = (1 - frac) * a[:, 16] + frac * a[:, 17]
    return (sky * a[:, 5] / a[:, 9] + sun * (a[:, 4] - a[:, 5]) / 50000)[:, None] + sun[:, None] * k


def corr(b, ghi):
    z = np.diff(np.log(np.c_[b[:, 4:7], ghi]), axis=0)[np.diff(b[:, 1]) == 6]
    return np.corrcoef(z.T)[:3, -1].mean()


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    assert len(k) == len(a) and np.isfinite(k).all()
    print(
        "logger count, days, stamps, usb seconds min median max",
        len(t),
        len(np.unique(t[:, 0])),
        np.unique(t[:, 2]),
        np.nanpercentile(t[:, 3], [0, 50, 100]),
    )
    for days in [[9, 11], [2, 3, 13, 14, 17], range(2, 18)]:
        b = t[np.isin(t[:, 0], days)]
        c = np.array([corr(b, (1 - f) * b[:, 11] + f * b[:, 12]) for f in np.arange(5) / 4])
        print(
            "pairs, lag -4..4, fraction 0..1",
            sum(np.diff(b[:, 1]) == 6),
            np.array([corr(b, b[:, j]) for j in range(7, 16)]),
            c,
        )
        if days == [9, 11]:
            f = c.argmax() / 4
    assert f == 0.75
    x = predict()
    sync = predict(f)
    for days in [[9, 11], [2, 3, 13, 14, 17], [17]]:
        mask = np.isin(a[:, 0], days)
        y = a[mask, 3:4]
        scores = np.c_[x[mask, :5], x[mask, 7], sync[mask, 3]] - y
        print(days, "MAE, mean over", abs(scores).mean(0), np.maximum(scores, 0).mean(0))
    print("max abs effects lx: limb, radius8, -10,+10,shade-5,+5,frame-10,+10")
    print(
        abs(np.c_[x[:, 1] - x[:, 0], x[:, 3] - x[:, 1], x[:, [5, 6, 8, 9, 10, 11]] - x[:, 3:4]]).max(0)
    )
    for day, h, seat in [(11, 16, 1), (17, 15.8, 1), (9, 16, 2), (13, 15.9, 2)]:
        j = np.where((a[:, 0] == day) & (a[:, 1] == h) & (a[:, 2] == seat))[0][0]
        print(
            day,
            "ref uniform limb area8 sync pos- pos+ shade- shade+",
            np.r_[a[j, 3], x[j, [0, 1, 3]], sync[j, 3], x[j, [5, 6, 8, 9]]],
        )
    n = 8192
    c = 1 - (1 - np.cos(np.deg2rad(0.266))) * (np.arange(n) + 0.5) / n
    mu = np.sqrt(1 - (1 - c * c) / np.sin(np.deg2rad(0.266)) ** 2)
    alpha = np.linspace(0.35, 0.8, 64)
    L = mu[:, None] ** alpha
    L /= c @ L / n
    assert np.max(abs(c @ L / n - 1)) < 1e-12
    assert abs(x[:, 10:] - x[:, 3:4]).max() < 0.01
    assert abs(x[:, 1] - x[:, 0]).max() > 100

    fine = np.loadtxt(root / "fine.csv", delimiter=",")
    err = np.abs((fine - k[:, :8]) * a[:, 16:17])
    print("refinement mean/max lx", err.mean(), err.max())
    assert err.max() < 500
    print("logger vs spec", t[(t[:, 0] == 11) & (t[:, 1] == 960), :4])
    for days in [[9, 11], [2, 3, 13, 14, 17]]:
        b = t[np.isin(t[:, 0], days)]
        print(
            "smooth corr 1,3,6",
            *[
                corr(b, b[:, 11 - i : 12 + i] @ w / sum(w))
                for i, w in enumerate([[1], [1, 1, 1], [1, 1, 1, 1, 1], [0.5, 1, 1, 1, 1, 1, 0.5]])
                if i != 2
            ],
        )
