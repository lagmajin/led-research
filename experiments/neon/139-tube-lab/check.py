import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from renderer.lightlab import Lab, WEIGHTS, direction
from renderer.lightlab.neon import Neon
from renderer.lightlab.fluorescent import Fluorescent
from renderer.lightlab.acuvivid import AcuVivid


def test():
    np.set_printoptions(suppress=True, precision=5, linewidth=160)
    from renderer.lightlab.window import daylight, tau

    probe = np.array([0.5, 1.0, 1.7, 2.0, 3.0])
    sun, sky = daylight(probe, 40)
    check = daylight(probe, 40, order=80)[1]
    print("daylight 40 deg distances direct sky max sky diff", probe, sun, sky, max(abs(sky - check)))
    assert np.allclose(sun[:4], 80000 * np.sin(np.deg2rad(40)) * tau(40)) and sun[-1] == 0
    assert max(abs(sky / check - 1)) < 0.02
    assert np.isclose(daylight(1.0, 30)[0], 40000 * tau(30))
    d = np.array([0.05, 0.1, 0.3, 1, 3])
    q = d[:, None] * [0, 0, 1]
    print(
        "L from lm/m 25mA, equivalent lm/m from 50mA L",
        193 / (np.pi**2 * 0.015),
        2160 * np.pi**2 * 0.015,
    )
    rows = []
    for params in [
        dict(bend=False, dark=False, rho=0, block=False),
        dict(bend=False, dark=False, rho=0),
        dict(bend=False, rho=0),
        dict(rho=0),
        {},
        dict(nx=96, na=24),
    ]:
        n = Neon(**params)
        lab = Lab(n)
        cd, lv = lab.scan(direction(0))
        e = lab.lux(q)
        edge = lab.lux([0.23, 0, 0.05])
        rows.append(np.r_[n.flux, cd, lv, e, edge])
        if n.block:
            assert abs(n.balance) < 1e-8
        assert np.isclose(lab.spectrum(direction(0)) @ WEIGHTS[:, 1], cd)
    print("flux cd Lv E05 E10 E30 E100 E300 edge05", np.array(rows), sep="\n")
    assert abs(rows[0][1] / (rows[0][0] / np.pi**2) - 1) < 0.01
    assert rows[1][0] < rows[0][0] and rows[2][-1] < rows[1][-1] and rows[4][0] > rows[3][0]
    print("relative mesh change %", 100 * (rows[5] / rows[4] - 1))
    assert max(abs(rows[5] / rows[4] - 1)) < 0.02
    n = Neon()
    l = Lab(n)
    probe = np.stack([np.linspace(-0.9, 0.9, 181), np.zeros(181), np.full(181, 0.05)], -1)
    fast = np.concatenate([l.lux(chunk) for chunk in np.array_split(probe, 10)])
    l.visible = n._visibility
    full = np.concatenate([l.lux(chunk) for chunk in np.array_split(probe, 10)])
    print("intersection tests, max diff", len(probe) * len(l.area), max(abs(fast - full)))
    assert np.array_equal(fast, full)
    l.visible = n.visible
    xyz = n.shape @ WEIGHTS
    phi = l.sphere(5, 10, 2)
    print(
        "xy, peak nm, flux by scan, residual %",
        xyz[:2] / xyz.sum(),
        360 + n.shape.argmax(),
        phi,
        100 * (phi / n.flux - 1),
    )
    assert abs(phi / n.flux - 1) < 0.01
    print("angles 0 30 60 80 90 longitudinal transverse")
    w = direction(np.array([0, 30, 60, 80, 90])[:, None], [0, 90])
    print(l.scan(w)[0])
    f = Fluorescent(depth=0.8)
    compare = [
        d,
        l.lux(q, far=True),
        l.lux(q) * 1000 / n.flux,
        Lab(f, order=12).lux(q) * 1000 / Lab(f, order=2).sphere(),
    ]
    if "--led" in sys.argv:
        led = AcuVivid()
        compare.append(Lab(led, order=32).lux(q) * 1000 / led.flux)
    print("m native point, equal 1000lm neon FL LED", np.column_stack(compare), sep="\n")


if __name__ == "__main__":
    test()
