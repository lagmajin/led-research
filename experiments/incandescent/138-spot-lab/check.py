import sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[2]))
from renderer.lightlab import Lab, WEIGHTS, direction, gauss
from renderer.lightlab.halogen import Halogen
from renderer.lightlab.fluorescent import Fluorescent
from renderer.lightlab.acuvivid import AcuVivid


def test():
    np.set_printoptions(suppress=True, linewidth=180)
    a = np.loadtxt(base / "gpu.csv", delimiter=",")
    assert a.shape == (16, 21) and a[:, 3].max() <= 2
    print("glass mirror lm lm10 disk lux at 5,10,30,100,300 cm; SD")
    for g in [0, 1]:
        for m in [0, 1]:
            r = a[(a[:, 0] == g) & (a[:, 1] == m), 4:]
            assert len(r) == 4
            print(g, m, r.mean(0).round(4), r.std(0, ddof=1).round(4))
    assert np.all(a[1::2, 6] > a[::2, 6]) and np.all(a[9::2, 6] < a[1:8:2, 6])
    matched = a[9::2, 6:11] / a[9::2, 11:16] - 1
    print("matched delta % mean, SD", 100 * matched.mean(0), 100 * matched.std(0, ddof=1))
    assert np.all(matched[:, 0] > 0)
    shuffled = a[9::2, 6:11] / a[9::2, 16:] - 1
    print("permutation % mean SD", 100 * shuffled.mean(0), 100 * shuffled.std(0, ddof=1))
    assert np.all(shuffled[:, :2] > 0)
    h = Halogen()
    l = Lab(h, order=2)
    phi = l.sphere(2.5, 90)
    xyz = h.raw @ WEIGHTS
    xy = xyz[:2] / xyz.sum()
    cd, lv = l.scan(direction(h.angle))
    beam = 2 * np.interp(cd[0] / 2, cd[::-1], h.angle[::-1])
    print(
        "lm analytic,integrated,delta%, cd,delta%, beam, Lv, chart lux, xy",
        h.flux,
        phi,
        (phi / 138 - 1) * 100,
        cd[0],
        (cd[0] / 307 - 1) * 100,
        beam,
        lv[0],
        xyz[1],
        xy,
    )
    assert abs(phi - h.flux) < 1e-6 and abs(phi / 138 - 1) < 0.05 and abs(beam - 27) < 3
    assert np.allclose(cd[:-1], h.cd[:-1]) and cd[-1] == 0
    assert np.allclose(l.spectrum(direction(0)) @ WEIGHTS[:, 1], cd[0])
    assert np.max(abs(xy - [0.4672, 0.4125])) < 0.01
    d = np.array([0.05, 0.1, 0.3, 1, 3, 10])
    q = d[:, None] * [0, 0, 1]
    e = Lab(h, order=24).lux(q)
    # axial disk integral, r=z*tan(theta)
    ref = []
    for z in d:
        t = np.arctan(h.radius / z)
        grid = np.deg2rad(h.angle)
        x, w = gauss(np.r_[grid[grid < t], t], 6)
        ref.append(2 / h.radius**2 * (w @ (np.sin(x) * np.interp(np.rad2deg(x), h.angle, h.cd))))
    print("max axial relative %", 100 * max(abs(e / ref - 1)))
    assert np.max(abs(e / ref - 1)) < 0.0001
    print("m finite point 1000lm GU10 FL")
    f = Fluorescent(depth=0.8)
    table = [
        d,
        e,
        l.lux(q, far=True),
        e * 1000 / h.flux,
        Lab(f, order=12).lux(q) * 1000 / Lab(f, order=2).sphere(),
    ]
    if "--led" in sys.argv:
        led = AcuVivid()
        table.append(Lab(led, order=32).lux(q) * 1000 / led.flux)
    print(np.column_stack(table).round(3))
    # Average over the same receiver disks as the GPU, via axial symmetry
    for order in (6, 10):
        lab = Lab(h, order=order)
        r, w = gauss([0, 1], 24)
        disk = np.array(
            [
                (2 * r * w) @ lab.lux(z * np.stack([r * np.tan(np.deg2rad(5)), 0 * r, 1 + 0 * r], -1))
                for z in d[:-1]
            ]
        )
        if order == 6:
            previous = disk
    print(
        "disk reference, convergence %, GPU residual %",
        disk,
        100 * (disk / previous - 1),
        100 * (a[9::2, 6:11].mean(0) / disk - 1),
    )
    assert np.max(abs(disk / previous - 1)) < 0.002


if __name__ == "__main__":
    test()
