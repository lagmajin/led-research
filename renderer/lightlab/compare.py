"""Build experiment 137 panel from the same Lab measurements."""

import json
from pathlib import Path
import numpy as np
from . import Lab, ROOT, WEIGHTS, direction
from .fluorescent import Fluorescent
from .acuvivid import AcuVivid


def measure(src, flux):
    lab = Lab(src, order=8)
    small = Lab(src, order=2)
    cd, lv = small.scan(direction(np.arange(90)))
    curves = []
    for h in [0.05, 0.1, 0.3, 1, 3, 10]:
        x = np.linspace(-0.9, 0.9, 181)
        q = np.stack([x, x * 0, x * 0 + h], -1)
        curves.append(np.concatenate([lab.lux(part) for part in np.array_split(q, 46)]).tolist())
    xyz = src.shape @ WEIGHTS
    return dict(
        flux=flux,
        xy=(xyz[:2] / xyz.sum()).tolist(),
        cd=cd.tolist(),
        lv=float(lv[0]),
        spd=(src.shape * 1e6).tolist(),
        curves=curves,
    )


def build(spot=False, neon=False):
    led = AcuVivid()
    flux = Lab(Fluorescent(), order=2).sphere()
    data = [
        measure(Fluorescent(bare=b, depth=d), 4300 if b else flux)
        for b in [False, True]
        for d in [0.8, 0]
    ]
    data.append(measure(led, led.flux))
    if spot:
        from .halogen import Halogen

        h = Halogen()
        data.append(measure(h, h.flux))
        gpu = np.loadtxt(ROOT / "experiments/incandescent/138-spot-lab/gpu.csv", delimiter=",")
        data.append(
            [
                gpu[(gpu[:, 0] == g) & (gpu[:, 1] == m), 4:].mean(0).tolist()
                for g in range(2)
                for m in range(2)
            ]
        )
    if neon:
        from .neon import Neon
        from .window import daylight

        for settings in [
            dict(bend=False, dark=False, block=False, rho=0),
            dict(bend=False, dark=False, rho=0),
            dict(bend=False, rho=0),
            dict(rho=0),
            {},
        ]:
            tube = Neon(**settings)
            data.append(measure(tube, tube.flux))
        x = np.linspace(0.25, 5, 476)
        data.append([[r.tolist() for r in daylight(x, a)] for a in [10, 20, 30, 40, 50, 60, 70]])
    here = Path(__file__).parent
    base = (here / "panel.html").read_text(encoding="utf8")
    graph = base.split("/*GRAPH_BEGIN*/")[1].split("/*GRAPH_END*/")[0]
    html = (
        (here / "compare.html")
        .read_text(encoding="utf8")
        .replace("/*STYLE*/", base.split("<style>")[1].split("</style>")[0])
        .replace("/*GRAPH*/", graph)
        .replace("/*DATA*/", json.dumps(data, allow_nan=False))
    )
    page = (
        ROOT
        / ("renderer/output139" if neon else "renderer/output138" if spot else "renderer/output137")
        / "index.html"
    )
    page.parent.mkdir(exist_ok=True)
    page.write_text(html, encoding="utf8")
    print(page)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--neon", action="store_true")
    choice.add_argument("--spot", action="store_true")
    build(**vars(parser.parse_args()))
