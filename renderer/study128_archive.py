"""Collect reductions for the NumPy-only verifier. Writes to output128 by default.
Publish only after reviewing the raw captures and any numerical differences.
"""

import json
import runpy
from study128_run import experiment, out, SHOTS


def read(k):
    return json.loads((out / (k + ".json")).read_text())


def collect():
    names = ["zoned", "narrow"]
    data = dict(
        version=1,
        resolution=[1920, 1080],
        gpu={k: read(f"test-{k}-bent-cuda_ad_spectral") for k in names},
        ibl=read("env-irradiance"),
        oled=read("control-metrics"),
        meshes=read("mesh-tests"),
        contacts=read("contacts"),
        room=read("comparisons"),
        photographs=read("photo-metrics"),
        psf=read("macro-bent-optics"),
        fidelity=read("fidelity"),
    )
    data["room"].pop("lines")
    for v in data["oled"].values():
        v["regions"] = {k: v["regions"][k] for k in ("wall", "table", "box")}
    for v in data["fidelity"]["values"].values():
        for key in v:
            v[key] = {k: v[key][k] for k in ("mae", "p999", "signed_sqrt_percent")}
    assert "Domdomegg" in data["photographs"]["photos"]
    for name in SHOTS:
        m = read(name)
        assert m["width"] == 1920 and m["spp"] == 32 and len(m["seconds"]) == m["blocks"]
    dest = out / "captures.json"
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    runpy.run_path(str(experiment / "check.py"))["published"](dest)
    print("Local capture reduction:", dest)


if __name__ == "__main__":
    collect()
