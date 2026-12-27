"""Equal-input control with and without a smooth refracting boundary.
Use a uniform 20 degree plane wave in every case. This is not the 1 mm spot.
"""

import json
import numpy as np
from study128_beam import measurement, register, models, reference, out


def run(scale=1.0):
    pars = (*models["caption"][:-1], 1.0e5)
    pars = (pars[0] / scale, *pars[1:])
    register(pars)
    a = np.deg2rad(20.0)
    eta = pars[3]
    gain = (
        (1 - reference["fresnel"](np.cos(a), 1.0, eta))
        * np.cos(a)
        / np.sqrt(1.0 - (np.sin(a) / eta) ** 2)
    )
    results = {}
    for tag in ("external", "beam", "open"):
        means = []
        for d in (0, 30, 60, 75, -60):
            raw = np.array(measurement(pars, float(d), 256, 12, tag, boundary=100 * scale))
            row = raw * gain if tag == "beam" else raw
            means.append(row.tolist())
            print(tag, d, "mean", row.mean(), "SE", row.std(ddof=1) / np.sqrt(len(row)), flush=True)
        results[tag] = means
    (out / ("plane.json" if scale == 1 else "plane-large.json")).write_text(
        json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    import sys

    run(10.0 if "--large" in sys.argv else 1.0)
