from day170 import setup, change, configure, data, background, exp, np

sc, u = setup(0.08, True)
change(sc, 10)
for x, y in [(20, 20), (20, -10), (10, 10)]:
    configure(sc, [x, y, 0])
    rows = []
    for row in data[:, 0]:
        rows.append([x, y, *row[:2], *background(sc, u, int(row[0]), row[1], 170)])
    np.savetxt(exp / f"test{x}_{y}.csv", rows, delimiter=",")
    print(x, y, flush=True)
