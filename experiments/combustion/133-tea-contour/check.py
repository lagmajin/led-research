from pathlib import Path
import sys, json
import numpy as np

d = json.loads(
    (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")).read_bytes()
)
cm = np.array(d["confusion"])
print(cm, cm.sum(), cm.trace() / cm.sum())
assert cm.trace() / cm.sum() > 0.99
area = np.prod(d["box"])
print("pixels", area, d["pixels"], 100 * (1 - d["pixels"] / area))
assert 0 < d["pixels"] <= area
# Exact piecewise integration for aligned cosine and two cone proposals
b = np.array([0, 1 - 0.0018, 1 - 0.00016, 1])
z = (b[:-1] + b[1:]) / 2
g = (z > b[1]) * 0.23 / 0.0018 + (z > b[2]) * 0.77 / 0.00016
for p in [0.32, 0.56]:
    q = (1 - p) * 2 * z + p * g
    assert np.all(q > 0)
    np.testing.assert_allclose([q @ np.diff(b), (2 * z / q * q) @ np.diff(b)], 1, rtol=1e-11)
for k, v in d["gates"].items():
    print(k, np.mean(v["means"]), v["split"])
print("arm time full extra wet outer wet99 center ref frame code")
for t in (30, 60):
    e, n, a = [d["runs"][str(t) + k] for k in "ENT"]
    for k, r in zip("ENT", [e, n, a]):
        seconds = 0
        counts = []
        for i, cap in zip(r["items"], [2 * t / 3, t / 3]):
            times = np.cumsum(d["times"][i["key"]]) + i["pilot"]
            assert i["blocks"] == sum(times < cap)
            seconds += times[i["blocks"] - 1]
            counts.append(i["blocks"] * i["spp"])
        print(
            k,
            round(seconds, 3),
            *counts,
            *[
                round(1e6 * x, 6)
                for x in (
                    r["wet"],
                    r["outer"],
                    r["wet99"],
                    r["tea"]["avg"],
                    r["tea"]["mae"],
                    r["frame"]["avg"],
                )
            ],
            round(r.get("frame_code", -1), 6),
        )
    assert a["items"][0] == e["items"][0]
    print(
        "wet/frame/code/center change %",
        *[
            round(100 * (x / y - 1), 3)
            for x, y in [
                (a["wet"], e["wet"]),
                (a["frame"]["avg"], e["frame"]["avg"]),
                (a["frame_code"], e["frame_code"]),
                (a["tea"]["avg"], e["tea"]["avg"]),
            ]
        ],
    )
    if len(sys.argv) == 1:
        assert (
            a["wet"] < e["wet"]
            and a["frame"]["avg"] <= e["frame"]["avg"]
            and a["frame_code"] <= e["frame_code"]
        )
