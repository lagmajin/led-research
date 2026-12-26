"""Re-fit the pilot observations and check MIS and recorded measurements."""

from pathlib import Path
import sys, json
import numpy as np

here = Path(__file__).resolve().parent
renderer = here.parents[2] / "renderer"
sys.path.insert(0, str(renderer))
from guide93 import learn

pilot = json.loads((renderer / "counter93.json").read_text())
x = np.random.default_rng(93).uniform(-1.8, 1.8, (64, 6))
x -= x.mean(1, keepdims=True)
mult, _ = learn(x, np.asarray(pilot["y"]))
assert np.allclose(mult, pilot["mult"], rtol=1e-8)
base = np.array([1, 4, 7.8, 9, 9, 7.2]) / 38
q = base * mult
q = 0.9 * q / q.sum() + 0.1 * base
assert np.all(q >= 0.1 * base) and np.isclose(q.sum(), 1.0)
print("base, learned", base, q)
# Discrete power-heuristic test on overlapping light and BSDF proposals.
rng = np.random.default_rng(931)
f = rng.uniform(0.1, 1, (1000, 6))
b = rng.dirichlet(np.ones(6), 1000)


def integrate(proposal, reverse):
    direct = proposal**2 / (proposal**2 + b**2)
    hit = b**2 / (reverse**2 + b**2)
    return (proposal * (f / proposal) * direct + b * (f / b) * hit).sum(1)


assert np.allclose(integrate(q, q), f.sum(1), rtol=1e-13, atol=0)
bad = np.max(abs(integrate(q, base) / f.sum(1) - 1))
assert bad > 0.01
print("wrong reverse max relative error", bad)
for fname in ["pilot", "equal"]:
    report = json.loads((here / (fname + ".json")).read_text())
    assert np.allclose(report["probs"], [base, q], atol=2e-6)
    rows = np.array(report["rows"])
    a, b = report["metrics"].values()
    print(fname, report["train"])
    for i, r in enumerate([a, b]):
        assert rows[rows[:, 0] == i, 1].sum() == r["spp"]
        n = rows[rows[:, 0] == i, 1]
        m = np.array(r["means"])
        r["seY"] = np.sqrt(
            np.sum(n * (m - np.average(m, weights=n)) ** 2) / 3 / n.sum()
        )
        print(
            i, "SPP, seconds, Y mean, SE", r["spp"], r["seconds"], r["meanY"], r["seY"]
        )
    for metric in [
        "noise",
        "noiseY",
        "p95",
        "displayRMSE",
        "linearRMSE",
        "wall",
        "table",
        "bar",
        "shelf",
        "meanY",
    ]:
        print(metric, a[metric], b[metric], 100 * (1 - b[metric] / a[metric]))
    print(
        "equal spp noise reduction %",
        100
        * (
            1
            - b["noise"]
            / a["noise"]
            * np.sqrt(b["spp"] / a["spp"] * a["budget"] / b["budget"])
        ),
    )
    print(
        "mean Y difference in combined SE",
        abs(a["meanY"] - b["meanY"]) / np.hypot(a["seY"], b["seY"]),
    )
