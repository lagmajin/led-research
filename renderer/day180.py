import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, np, old, mi, exp as prior
import day169_render
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

out = prior.parent / "180-horizon"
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


def fill(grid, valid):
    med = np.nanmedian(np.where(valid, grid, np.nan), axis=1)[:, None]
    z = np.arange(128)[:, None]
    upper = np.minimum.accumulate(np.where(valid, z, 128)[::-1], axis=0)[::-1]
    assert upper.max() < 128
    return np.where(valid, grid, med), np.take_along_axis(grid, upper, axis=0)


cv = old.prev.cv2
remap = cv.remap


def capture(*args, **kw):
    global raw
    raw = remap(*args, **kw)
    return raw.copy()


rows = []
audit = []
for idx, (day, h) in enumerate(keys):
    day = int(day)
    beam = old.record("SkyIrradiance", day, h)[2]
    with patch.object(cv, "remap", capture):
        nominal = old.prev.sky(day, h, exclude=beam > 100)
    w = m.position(day, h)
    dot = mu * w[2] + np.sqrt(1 - mu**2) * (np.cos(phi) * w[0] + np.sin(phi) * w[1])
    missing = (raw <= 0) & (mu < 0.25)
    for radius in [8, 4, 12] if idx == 97 else [8]:
        cap = (dot >= np.cos(np.radians(radius))) & (beam > 100)
        valid = (raw > 0) & ~cap
        med, alt = fill(raw, valid)
        if radius == 8:
            assert np.allclose(med / (2 * np.mean(med * mu)), nominal)
            for angle in [90, 180, 270]:
                test = np.roll(missing, angle, axis=1) & valid
                a, b = fill(raw, valid & ~test)
                audit.append(
                    [
                        idx,
                        angle,
                        missing.sum(),
                        missing[:, 180:225].sum(),
                        test.sum(),
                        raw[test].sum(),
                        *[abs(x[test] - raw[test]).sum() for x in [a, b]],
                    ]
                )
        for mode in [0, 1] if idx == 97 else [1]:
            grid = np.where(missing & ~cap, alt, med) if mode else med
            grid = grid / (2 * np.mean(grid * mu))
            actual = old.prev.sky(
                day,
                h,
                exclude=beam > 100,
                mask=radius,
                horizon="upper" if mode else "median",
            )
            assert np.array_equal(grid, actual)
            with patch.object(old.prev, "sky", return_value=actual):
                u(h, day)
            sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
            sun.update()
            for seed in [178, 179, 180, 181] if idx == 97 else [176, 177]:
                rows.append(
                    [
                        idx,
                        radius,
                        mode,
                        seed,
                        *old.prev.meter(sc, 1048576 if idx == 97 else 65536, seed)[
                            :, 1
                        ],
                    ]
                )
np.savetxt(out / "audit.csv", audit, delimiter=",")
np.savetxt(out / "meters.csv", rows, delimiter=",")
