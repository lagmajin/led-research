"""Build the local, offline instrument panel with the same numerical lab as check.py."""

from pathlib import Path
import json
import numpy as np
from . import Lab, ROOT, NM, direction
from .acuvivid import AcuVivid


def build():
    led = AcuVivid()
    lab = Lab(led, order=2)
    angles = np.arange(0, 90, 0.5)
    cd, lv = lab.scan(direction(angles[:, None], [0, 45, 90]))
    heights = np.array(
        [
            0.05,
            0.075,
            0.1,
            0.15,
            0.2,
            0.3,
            0.5,
            0.75,
            1,
            1.2192,
            1.5,
            1.8288,
            2,
            2.4384,
            3,
            3.048,
            3.6576,
            4.2672,
            4.8768,
            5,
            10,
        ]
    )
    offsets = np.arange(-30, 31) / 100
    probe = heights[:, None] * [0, 0, 1]

    def sample(s):
        # Detailed axial readout and cheaper transects for display.
        line = Lab(s, order=8)
        curves = []
        for h in heights:
            curves.append(line.lux(np.stack([offsets, offsets * 0, offsets * 0 + h], -1)))
        return dict(axis=Lab(s, order=32).lux(probe).tolist(), lines=np.round(curves, 5).tolist())

    data = dict(
        sphere=lab.sphere(0.5, 22.5),
        spd=led.spd.tolist(),
        nm=NM.tolist(),
        xyz=led.xyz.tolist(),
        cd=cd.tolist(),
        lv=lv.tolist(),
        heights=heights.tolist(),
        source=[sample(s) for s in (led, AcuVivid(contrast=0.75), AcuVivid(lambert=True))],
        point=lab.lux(probe, far=True).tolist(),
    )
    dst = ROOT / "renderer/output136"
    dst.mkdir(exist_ok=True)
    template = Path(__file__).with_name("panel.html").read_text(encoding="utf8")
    page = dst / "index.html"
    page.write_text(template.replace("/*DATA*/", json.dumps(data, allow_nan=False)), encoding="utf8")
    print(page)


if __name__ == "__main__":
    build()
