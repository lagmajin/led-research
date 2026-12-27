from day167_cal import integral, exp, np
from day167 import setup

rows = []
for alpha in [0.30, 0.08]:
    sc, _ = setup(alpha, True)
    bs = next(o.bsdf() for o in sc.shapes() if o.id() == "GreyTableTop")
    for wl in [380, 381, 450, 550, 650, 780]:
        rows.append([alpha, wl, *integral(alpha, 0, 96, 0, bs, wl)])
np.savetxt(exp / "verify.csv", rows, delimiter=",")
