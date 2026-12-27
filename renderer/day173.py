from day170 import m, np, data, exp as prior

exp = prior.parent / "173-direction"
keys = np.vstack(
    [
        data[:, 0, :2],
        np.loadtxt(exp.parent / "152-angular/extra.csv", delimiter=",")[:, :2],
    ]
)
np.savetxt(
    exp / "minutes.csv",
    [
        [day, h, *m.position(int(day), h), *m.minutes(int(day), h).ravel()]
        for day, h in keys
    ],
    delimiter=",",
)
