"""Joint visibility on the recorded afternoons, retaining only partial apertures."""

from day146 import m, d, np, out, prepare, aperture
from day147_fit import solve

dest = out.with_name("output155")
dest.mkdir(exist_ok=True)
sc, init = prepare(float(np.median(solve()[2]) - 120))
rows = []
for day in [2, 3, 9, 11, 13, 14, 17]:
    for n in [8192, 32768]:
        uv = aperture(n) * 0.008
        e = np.tile(d.eyes[1], (n, 1))
        e[:, [0, 2]] += uv
        # 151 identified a single 50% transition per day in this interval.
        timing = np.loadtxt(
            dest.parents[1] / "experiments/radiometry/151-aperture/sweep.csv",
            delimiter=",",
        )
        a = timing[(timing[:, 0] == day) & (timing[:, 2] == 0) & (timing[:, 3] == 0)]
        mid = a[np.argmin(abs(a[:, 5] - 0.5))]
        for sec in range(-90, 91, 15):
            t = mid[1] + (mid[4] + sec) / 3600
            q = m.disk(m.position(day, t), n)
            win = m.visibility(sc, q, e.T.copy())
            plate = uv[:, 0] + 0.004 * q[:, 0] / (-q[:, 1]) >= -0.008
            rows.append([day, n, t, win.mean(), plate.mean(), (win & plate).mean()])
np.savetxt(dest / "partial.csv", rows, delimiter=",")
