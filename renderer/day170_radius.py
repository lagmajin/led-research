from day170 import setup, change, configure, data, background, exp, np

sc, u = setup(0.08, True)
change(sc, 0)
configure(sc, [0] * 3, 0.004)
np.savetxt(
    exp / "radius4.csv",
    [[0, *row[:2], *background(sc, u, int(row[0]), row[1], 170)] for row in data[:, 0]],
    delimiter=",",
)
