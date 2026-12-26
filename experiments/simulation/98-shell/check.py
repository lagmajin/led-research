"""CPU verification of the stored MC data, phase correction and spectral calibration."""

from pathlib import Path
import sys, json, numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "renderer"))
from model98 import root, domain, shopq, testset

data = json.loads((here / "measurements.json").read_text())
m = data["gpu"]
x = np.loadtxt(root / "slab98.csv", delimiter=",")
assert np.allclose(x[:, 0], np.arange(380, 781, 20))
d = x[:, 5] - x[:, 1]
print(
    "flat plate held-out rmse, max pp, ballistic max %",
    100 * np.sqrt(np.mean(d[1::2] ** 2)),
    100 * abs(d[1::2]).max(),
    100 * x[:, 6].max(),
)
assert abs(d[1::2]).max() < 0.02
for i in (0, 8, 20):
    print("nm measured,flat MC,shell", x[i, 0], x[i, 1], x[i, 5], m["shop"]["ref"][i])
with np.load(root / "net98.npz") as z:
    for label, q in [("shop", shopq()), ("holdout", testset())]:
        coeff = np.tanh((2 * domain(q) - 1) @ z["w"] + z["b"]) @ z["v"]
        t = m[label]
        assert np.all((coeff[:, 0] > 0) & (coeff[:, 0] < 1))
        err = np.sqrt(np.mean((coeff[:, 0] - t["ref"]) ** 2))
        assert abs(err - t["neural"]["flux"]) < 5e-6
        assert t["corrected"]["meanMax"] < 1e-6 and t["noise"] > 1e-5
        print(
            label, "trunc multi noise NNflux", t["trunc"], t["multi"], t["noise"], err
        )
print(
    "512 max truncation",
    m["holdout"]["trunc512"],
    "tail16-31,32-63",
    m["halfRMS"],
    m["tailRMS"],
    "refFieldNoise",
    m["shop"]["noiseField"],
    "shared",
    m["shared"],
)
for key, s in data["scene"].items():
    v = m["shop"][key]
    h = m["holdout"][key]
    assert len(m["ms"][key]) == 15 and s["min"] > 0
    print(
        key,
        "GPU ms",
        np.percentile(m["ms"][key], [25, 50, 75]),
        "persistent, pool",
        v["modelBytes"],
        v["reserved"],
    )
    print(
        "holdout RMS/max/flux, shop field RMS/selected",
        h["rmse"],
        h["maximum"],
        h["flux"],
        v["field"],
        v["selected"],
    )
    print(
        "scene s,MiB,rmse,relative mean %",
        sum(s["times"]),
        s["peak"] / 2**20,
        s["display"],
        100 * s["room_rel"],
    )
print("speed ratio full/NN", np.median(m["ms"]["full"]) / np.median(m["ms"]["neural"]))

mix=json.loads((here/'mix.json').read_text())
for k,v in mix.items():
    assert abs(v['total']-1)<.01 and np.isclose(sum(v['groups'].values()),v['total'])
    print(k,'mask, higher, total, groups (%)',100*v['mask'],100*v['higher'],100*v['total'],{n:100*x for n,x in v['groups'].items()})
