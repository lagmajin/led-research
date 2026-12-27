"""Small profiles for independent verification of the GPU + renderer + PDF test."""

import json
import numpy as np
from study128_wax import angles, models, reference, out


def read(label):
    return json.loads((out / (label + ".json")).read_bytes())


def report():
    gpu = read("wax-gpu")
    data = dict(gpu=gpu, external=read("beam-external"), timing=read("wax-timing"), beam={})
    for name in models:
        rows = read(f"beam-{name}-100")
        x = np.array([rows[str(int(a))] for a in angles])
        assert x.shape == (31, 16)
        data["beam"][name] = dict(means=x.mean(1).tolist(), se=(x.std(1, ddof=1) / 4).tolist())
    curves = reference["captured"](data)
    (out / "wax.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    trans = 1 - reference["fresnel"](np.cos(np.deg2rad(angles)), 1.0, 1.4)
    visual = {"measured": reference["MEASURED"].tolist(), "fresnel": (trans / trans.max()).tolist()}
    for name in models:
        for key in ("full", "multiple", "renderer"):
            visual[name + "-" + key] = np.round(curves[name][key], 6).tolist()
    (out / "wax.js").write_text("window.waxCurves=" + json.dumps(visual) + ";\n")


if __name__ == "__main__":
    report()
