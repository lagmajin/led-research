import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "181-acceptance"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
sc, u = setup(0.08, True)
with TemporaryDirectory() as temp:
    day169_render.exp = Path(temp)
    change(sc, 0)
configure(sc, [0] * 3)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
from day170 import m

mu = (np.arange(128)[:, None] + 0.5) / 128
phi = (np.arange(360) + 0.5) * np.pi / 180
from solar_acceptance import acceptance

rows = []
for idx, (day, h) in enumerate(keys):
    day = int(day)
    beam = old.record("SkyIrradiance", day, h)[2]
    if beam <= 100:
        continue
    grid = old.prev.sky(day, h, exclude=False)
    w = m.position(day, h)
    dot = mu * w[2] + np.sqrt(1 - mu**2) * (np.cos(phi) * w[0] + np.sin(phi) * w[1])
    angle = np.arccos(np.clip(dot, -1, 1))
    for mode, f in enumerate(
        [acceptance(angle), (angle < np.radians(2.5)).astype(float)]
    ):
        residual = grid * (1 - f)
        norm = 2 * np.mean(mu * residual)
        if mode == 0:
            actual = old.prev.sky(day, h, exclude=True, acceptance_model=acceptance)
            assert np.allclose(actual, residual / norm, rtol=1e-10, atol=1e-10)
        with patch.object(old.prev, "sky", return_value=residual / norm):
            u(h, day)
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        for seed in [176, 177]:
            rows.append(
                [idx, beam, mode, seed, norm, *old.prev.meter(sc, 65536, seed)[:, 1]]
            )
np.savetxt(out / "meter.csv", rows, delimiter=",")
