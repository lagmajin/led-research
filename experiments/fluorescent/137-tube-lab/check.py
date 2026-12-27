import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from renderer.lightlab import Lab, State, WEIGHTS, direction
from renderer.lightlab.fluorescent import Fluorescent
from renderer.lightlab.acuvivid import AcuVivid


def test():
    f = Fluorescent()
    t = np.deg2rad(np.arange(0, 91, 5))
    c = np.trapezoid(f.cd, dx=np.pi / 12, axis=0) * 4
    flux = np.sum(
        c[:-1] * np.cos(t[:-1]) - c[1:] * np.cos(t[1:]) + np.diff(c) / np.diff(t) * np.diff(np.sin(t))
    )
    lab = Lab(f, order=2)
    total = lab.sphere()
    xyz = f.shape @ WEIGHTS
    print(
        "lm closed, sphere, ratio to lamp %, xy", flux, total, 100 * total / f.flux, xyz[:2] / xyz.sum()
    )
    assert abs(total - flux) < 1e-6 and 0 < total < f.flux
    w = direction(np.arange(0, 91, 5), np.arange(0, 91, 15)[:, None])
    for depth in [0, 0.8]:
        l = Lab(Fluorescent(depth=depth), order=2)
        cd, lv = l.scan(w)
        assert np.allclose(cd, f.cd) and np.allclose(l.spectrum(direction(0)) @ WEIGHTS[:, 1], cd[0, 0])
        print(
            "depth max cd error, L0 Lcenter Lend",
            depth,
            abs(cd - f.cd).max(),
            lv[0, 0],
            l.luminance(np.array([[0, 0, 0], [f.length / 2, 0, 0]]), direction(0)),
        )
    b = Fluorescent(bare=True)
    bare = Lab(b, order=2)
    print("bare sphere lm, L0, area", bare.sphere(15, 30), bare.scan(direction(0))[1], bare.area.sum())
    assert np.isclose(bare.area.sum(), np.pi * b.length * b.width)
    assert np.isclose(bare.sphere(15, 30), 4300, rtol=0.001)
    d = np.array([0.05, 0.1, 0.3, 1.0, 3.0, 10.0])
    q = d[:, None] * [0, 0, 1]

    def series(bare, depth, n):
        src = Fluorescent(bare=bare, depth=depth)
        l = Lab(src, order=n)
        return np.array([l.lux(q), l.lux(q + [src.length / 2, 0, 0])])

    for tube in [False, True]:
        a, u = [series(tube, x, 12) for x in (0, 0.8)]
        v = series(tube, 0.8, 18)
        print("bare", tube, "max order 12/18 delta %", 100 * np.max(abs(u / v - 1)))
        assert np.max(abs(u / v - 1)) < 0.005
        print("m center uniform/dim ends, edge uniform/dim ends")
        print(np.column_stack([d, a.T[:, 0], u.T[:, 0], a.T[:, 1], u.T[:, 1]]).round(3))
        k = 2 * 0.06 / (3 * Fluorescent(bare=tube).length)
        m = series(tube, 0.4, 12)
        err = np.max(abs(m - (a + (1 - 0.8 * k) * u) / (2 * (1 - 0.4 * k))))
        print("two basis max lux error", err)
        assert err < 1e-9
        assert u[0, 0] > a[0, 0] and u[1, 0] < a[1, 0]
        assert (
            abs(a[0, -1] * 100 / float(Lab(Fluorescent(bare=tube), order=8).scan(direction(0))[0]) - 1)
            < 0.02
        )
    desks = np.loadtxt(Path(__file__).with_name("desks.csv"), delimiter=",")
    weights = WEIGHTS[20:421, 1].copy()
    weights[[0, -1]] *= 0.5
    integrated = desks[:, 1:] @ weights
    print("measured, SPD lux, difference", desks[:, 0], integrated, integrated - desks[:, 0])
    assert np.max(abs(integrated / desks[:, 0] - 1)) < 0.003
    # 16-bounce estimates recorded from office92.py --fluorescent
    pred = np.array([117.20487981, 402.1520089, 531.35374861])
    print(
        "room measured raw LLF0.8 residual",
        np.column_stack([desks[:, 0], pred, 0.8 * pred, 0.8 * pred - desks[:, 0]]).round(3),
    )
    assert np.max(abs(0.8 * pred - desks[:, 0])) > 50
    if "--led" in sys.argv:
        led = AcuVivid()
        print("equal 1000 lm: m fixture bare LED, native LED")
        print(
            np.column_stack(
                [
                    d,
                    series(False, 0.8, 12)[0] * 1000 / total,
                    series(True, 0.8, 12)[0] * 1000 / b.flux,
                    Lab(led, State(scale=1000 / led.flux), order=32).lux(q),
                    Lab(led, order=32).lux(q),
                ]
            ).round(3)
        )


if __name__ == "__main__":
    test()
