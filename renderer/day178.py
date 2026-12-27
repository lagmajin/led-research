import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "178-skymap"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
import sys

fine = "--fine" in sys.argv
rows = []
for idx, (day, h) in enumerate(keys):
    day = int(day)
    if fine and (day != 13 or h != 16.8):
        continue
    for lag in [0, 1, 2] if fine else [-1, 1]:
        hour = round(h + 0.1 * (0 if lag == 2 else lag), 1)
        if not np.any((keys[:, 0] == day) & np.isclose(keys[:, 1], hour)):
            continue
        beam = old.record("SkyIrradiance", day, hour)[2]
        a = old.prev.sky(day, hour, exclude=beam > 100)
        with patch.object(old.prev, "sky", return_value=a):
            u(h, day)
        if lag != 2:
            sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        for seed in [178, 179, 180, 181] if fine else [176, 177]:
            rows.append(
                [
                    idx,
                    day,
                    h,
                    lag,
                    seed,
                    *old.prev.meter(sc, 1048576 if fine else 65536, seed)[:, 1],
                ]
            )
np.savetxt(out / ("fine.csv" if fine else "adjacent.csv"), rows, delimiter=",")
