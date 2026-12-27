"""Offline numerical checks plus UL data when available. Run --measured to require the original files."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from lightlab import Lab, State, direction, WEIGHTS, NM, ROOT, gauss
from lightlab.acuvivid import AcuVivid


class Lambert:
    """Square of side 2 m, L_v=1 cd/m² and flat spectral radiance."""

    def surface(self, order):
        x, w = gauss([-1, 1], order)
        u, v = np.meshgrid(x, x)
        pos = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], 1)
        return pos, np.broadcast_to([0, 0, 1], pos.shape), np.outer(w, w).ravel()

    def radiance(self, xyz, omega, nm, state):
        scale = state.scale / WEIGHTS[:, 1].sum()
        return np.broadcast_to(
            scale, np.broadcast_shapes(np.shape(xyz)[:-1], np.shape(omega)[:-1]) + (len(nm),)
        )


def analytic():
    lab = Lab(Lambert(), order=2)
    flux = lab.sphere(theta_step=15, phi_step=90, order=5)
    e = Lab(Lambert(), order=24).lux([0, 0, 1])
    exact = 4 * np.arctan(1 / np.sqrt(2)) / np.sqrt(2)
    print("Lambert flux lm, on-axis lux, exact", flux, e, exact)
    np.testing.assert_allclose([flux, e], [4 * np.pi, exact], rtol=1e-10)
    assert lab.lux([0, 0, -1]) == 0 and lab.lux([0, 0, 1], [0, 0, 1]) == 0
    assert np.isclose(lab.scan([0, 0, 1])[0], 4)
    assert np.isnan(lab.scan([0, 0, -1])[1])


def measured():
    s = AcuVivid()
    lab = Lab(s, order=2)
    f = lab.sphere(0.5, 22.5)
    xy = s.xyz[:2] / s.xyz.sum()
    print("SPD lm / IES lm / 4pi lm / xy", s.xyz[1], s.flux, f, *xy)
    print(
        "delta % sphere, gonio, SPD relative to IES",
        100 * (s.xyz[1] / 329.3 - 1),
        100 * (f / 328.7 - 1),
        100 * (s.xyz[1] / f - 1),
    )
    assert abs(s.xyz[1] - 329.3) < 0.05 and abs(f - 328.7) < 0.05
    np.testing.assert_allclose(xy, [0.3233, 0.3279], atol=0.00005)
    assert abs(f - s.flux) < 1e-8
    assert np.isclose(lab.lux([0, 0, 1], [0, 0, -2]), lab.lux([0, 0, 1]))
    assert lab.lux([0, 0, 1], [0, 0, 1]) == 0.0
    for state in [State(kelvin=310), State(hours=10), State(seconds=1)]:
        try:
            Lab(s, state).scan([0, 0, 1])
        except ValueError:
            continue
        raise AssertionError("unsupported state silently accepted")
    assert abs(lab.sphere(5, 15) - f) < 0.04
    print("5/15 degree cells lm", lab.sphere(5, 15))
    # Test that the optional photometric shortcut and the generic spectral path agree.
    rng = np.random.default_rng(136)
    w = direction(rng.uniform(0, 89.99, 100), rng.uniform(-360, 720, 100))
    spectrum = lab.spectrum(w)
    cd = lab.scan(w)[0]
    np.testing.assert_allclose(spectrum @ WEIGHTS[:, 1], cd, rtol=2e-12)
    np.testing.assert_allclose(Lab(s, State(scale=0.4), order=2).scan(w)[0], 0.4 * cd)
    assert np.all(lab.spectrum([0, 0, -1]) == 0)
    np.testing.assert_allclose(f * s.shape @ WEIGHTS[:, 1], f)
    print("spectral/direct max cd", abs(spectrum @ WEIGHTS[:, 1] - cd).max())
    # UL 11714176.22 pp.7-8. Derived photometric tables, not additional independent readings.
    reported = np.array(
        [
            [29190] * 3,
            [27940, 28820, 28790],
            [27330, 28200, 28130],
            [25510, 26410, 26320],
            [21870, 22520, 22410],
            [14640, 15010, 14730],
        ]
    )
    degrees = np.array([0, 45, 55, 65, 75, 85])
    i, l = lab.scan(direction(degrees[:, None], [0, 45, 90]))
    print("deg cd/m² C0 C45 C90")
    for angle, row in zip(degrees, l):
        print(angle, *row.round(3))
    err = abs(l - reported)
    print(
        "luminance abs mean/max, relative max %, nadir cd",
        err.mean(),
        err.max(),
        (err / reported).max() * 100,
        i[0, 0],
    )
    assert err.max() < 13 and (err / reported).max() < 0.001
    assert np.any(err > 5)  # rounding to tens alone is insufficient
    feet = np.arange(4, 17, 2)
    fc = np.array([6.91, 3.07, 1.73, 1.11, 0.768, 0.564, 0.432])
    xyz = feet[:, None] * 0.3048 * [0, 0, 1]
    point = lab.lux(xyz, far=True)
    area = Lab(s, order=32).lux(xyz)
    print("ft report_lx far_lx finite_lx")
    for row in zip(feet, fc / 0.3048**2, point, area):
        print(*np.round(row, 6))
    delta = abs(point * 0.3048**2 - fc)
    assert np.all(delta < np.where(feet <= 10, 0.005, 0.0005))
    print("fc abs max / percent max", delta.max(), 100 * (delta / fc).max())
    h = np.array([0.05, 0.1, 0.3, 1, 3, 10])
    q = h[:, None] * [0, 0, 1]
    p = lab.lux(q, far=True)
    uniform = Lab(s, order=32).lux(q)
    alt = AcuVivid(contrast=0.75)
    np.testing.assert_allclose(Lab(alt, order=2).scan(w)[0], cd, rtol=1e-12)
    ends = Lab(alt, order=32).lux(q)
    flat = Lab(AcuVivid(lambert=True), order=32).lux(q)
    print("m point uniform ends Lambert point_err% ends_err%")
    for row in zip(h, p, uniform, ends, flat, 100 * (p / uniform - 1), 100 * (ends / uniform - 1)):
        print(*np.round(row, 6))
    assert p[0] > 3 * uniform[0] and ends[0] < 0.6 * uniform[0]
    for order in (8, 16, 32):
        fine = Lab(s, order=2 * order).lux(q)
        diff = abs(Lab(s, order=order).lux(q) / fine - 1)
        print("orders max delta %", order, order * 2, 100 * diff.max())
    assert diff.max() < 0.0001
    # Force the generic spectral route on the same 6144 surface positions.
    dense = Lab(s, order=32)
    value = dense.lux([0, 0, 1])
    dense.fast = None
    integral = dense.lux([0, 0, 1])
    np.testing.assert_allclose(value, integral, rtol=2e-12)
    print(
        "Y spectral products direct vs precomputed / abs lux error",
        len(dense.area) * len(NM),
        len(NM),
        abs(value - integral),
    )
    # finite area -> far field with direction held fixed
    a = Lab(s, order=8).lux([0, 0, 1e5]) * 1e10
    print("asymptotic cd", a)
    assert abs(a - 110.6) < 0.001


if __name__ == "__main__":
    analytic()
    if (
        not all(
            (ROOT / "renderer/local-data" / ("acuvivid." + ext)).is_file() for ext in ("ies", "spdx")
        )
        and "--measured" not in sys.argv
    ):
        print("SKIP UL measurements; run python renderer/fetch_acuvivid.py then check.py --measured")
    else:
        measured()
