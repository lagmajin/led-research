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


def build():
    led = AcuVivid()
    flux = Lab(Fluorescent(), order=2).sphere()
    data = [
        measure(Fluorescent(bare=b, depth=d), 4300 if b else flux)
        for b in [False, True]
        for d in [0.8, 0]
    ]
    data.append(measure(led, led.flux))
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
    page = ROOT / "renderer/output137/index.html"
    page.parent.mkdir(exist_ok=True)
    page.write_text(html, encoding="utf8")
    print(page)


if __name__ == "__main__":
    build()
