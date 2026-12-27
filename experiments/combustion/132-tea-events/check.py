"""Audit the recorded capture, with optional path to a fresh results file."""

import sys, json
from pathlib import Path
import numpy as np

s = json.loads(
    (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")).read_bytes()
)
for narrow, wide, f in [(0.00045, 0.018, 0.78), (0.00016, 0.0018, 0.77)]:
    # integrate the piecewise proposal for a zenith axis and Lambertian control.
    b = np.array([0, 1 - wide, 1 - narrow, 1])
    z = (b[1:] + b[:-1]) / 2
    g = (z > 1 - wide) * (1 - f) / wide + (z > 1 - narrow) * f / narrow
    q = 0.68 * 2 * z + 0.32 * g
    mass = q @ np.diff(b)
    energy = (2 * z / q * q) @ np.diff(b)
    print(
        "cone degrees, mass, energy", np.degrees(np.arccos(1 - np.array([narrow, wide]))), mass, energy
    )
    np.testing.assert_allclose([mass, energy], 1, atol=1e-11, rtol=0)
print("critical deg", np.degrees(np.arcsin(1 / 1.333)))
for k, a in s["paths"].items():
    assert a["water"] == a["n"] == a["counts"]["R"] + a["counts"]["E"]
    assert a["unfinished"] == 0 and a["closure"] < 0.001
    layers = np.mean(a["layers"], 1)
    assert abs(sum(layers) - a["total"]) < 1e-6
    print(k, a["counts"], layers, a["split"])
print("ref split", 1e6 * s["reference"]["avg"])
for t in (30, 60):
    runs = [s["runs"][f"r132-{t}{k}"] for k in "ABCPDE"]
    print("id sec spp mean medianSplit avgSplit p99Split maxSplit MAE p99error teaCode frameCode")
    for k, r in zip("ABCPDE", runs):
        assert sum(i["cap"] for i in r["items"]) == t
        for i in r["items"]:
            assert i["seconds"] < i["cap"] <= i["seconds"] + i["next"]
        print(
            k,
            round(r["time"], 3),
            [i["blocks"] * i["spp"] for i in r["items"]],
            *[
                round(r["tea"][key] * 1e6, 5)
                for key in ("mean", "med", "avg", "p99", "peak", "mae", "p99_ref")
            ],
            round(r["tea_code"], 3),
            round(r["frame_code"], 3),
        )
    for key in ("avg", "p99", "mae"):
        print(
            key, "reduction from B %", round(100 * (1 - runs[-1]["tea"][key] / runs[1]["tea"][key]), 3)
        )
