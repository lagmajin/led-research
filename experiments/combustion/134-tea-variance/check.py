"""Replay audit statistics, with a separate allocation and estimator sanity check."""

import itertools, json, sys
from pathlib import Path
import numpy as np

d = json.loads(
    (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")).read_bytes()
)
rng = np.random.default_rng(134)
var = np.array([1.0, 4.0, 9.0, 20.0])
floor = np.array([5, 5, 2, 2])
levels = floor[:, None] + np.arange(6)
gain = var[:, None] / (levels * (levels + 1))
alloc = floor + np.bincount(np.argsort(-gain.ravel())[:6] // 6, minlength=4)
opt = min(sum(var / (floor + np.array(i))) for i in itertools.product(range(7), repeat=4) if sum(i) == 6)
np.testing.assert_allclose(sum(var / alloc), opt)
print("toy allocation, loss", alloc, opt)
# Means of the same signal with unequal variances
x, y = rng.normal(size=(2, 100000)) * np.array([[4.0], [1.0]]) + 1
for z in (y, (x + y) / 2, (x + 16 * y) / 17):
    print("simulated", z.mean(), z.var())
    assert abs(z.mean() - 1) < 0.025
assert np.isclose(((x + y) / 2).var(), 4.25, rtol=0.025)
assert d["marginal"][0] >= d["marginal"][1] * (1 - 1e-10)
for mode in ("hist", "shared"):
    c, o = map(np.array, d[mode])
    assert c.sum() == 3500 and o.sum() == 6805
    assert not c[:5].any() and not o[:2].any()
    slots = sum(np.dot(v, np.arange(len(v))) for v in (c, o))
    assert slots == 41220
    print(mode, slots, slots * 128, 3500 * 5, 6805 * 2, slots - 3500 * 5 - 6805 * 2)
for t in (30, 60):
    r = {k: d["runs"][str(t) + k] for k in "ETVUWX"}
    print("mode seconds central_min_spp frame wet central p99 refMAE frameCode teaCode")
    for k, a in r.items():
        m, p = a["items"]
        seconds = 0
        for h in (m, p):
            times = np.cumsum(d["times"][h["key"]]) + h["pilot"]
            assert np.isclose(times[h["blocks"] - 1], h["seconds"])
            seconds += h["seconds"]
        assert seconds <= t
        n = (0 if k == "X" else m["blocks"] * 32 - (128 if k == "W" else 0)) + p["spp"] * p["blocks"] * (
            5 if k in "VWX" else 1 if k == "E" else 4
        )
        print(
            k,
            round(seconds, 4),
            n,
            *[
                round(v * 1e6, 6)
                for v in (a["frame"]["avg"], a["wet"], a["tea"]["avg"], a["tea"]["p99"], a["tea"]["mae"])
            ],
            round(a["frame_code"], 6),
            round(a["tea_code"], 6),
        )
    u, x = r["U"], r["X"]
    assert u["items"][0] == x["items"][0]

    def metrics(a):
        return np.array(
            [
                a["frame"]["avg"],
                a["wet"],
                a["tea"]["avg"],
                a["tea"]["p99"],
                a["tea"]["mae"],
                a["frame_code"],
                a["tea_code"],
            ]
        )

    print("reduction %", np.round(100 * (1 - metrics(x) / metrics(u)), 4))
    if len(sys.argv) == 1:
        assert np.all(metrics(x) < metrics(u))
        assert u["items"][1]["blocks"] == x["items"][1]["blocks"]
    b, c = [np.array(a["resplit"]) for a in (u, x)]
    print("resplit wins", np.sum(c < b, axis=0))
