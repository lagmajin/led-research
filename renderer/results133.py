from analysis133 import meta, file, XYZ
import json, numpy as np

d = meta("results")
d["gates"] = {}
for k in "NT":
    f = np.load(file("events-" + k, ".npz"))
    tir = (f["all"].astype(float) - f["notir"]) @ XYZ[1] * 1e6
    d["gates"][k] = dict(
        means=tir.mean((1, 2)).tolist(), split=abs(tir[::2].mean(0) - tir[1::2].mean(0)).mean()
    )
d["times"] = {k: meta(k)["times"] for k in "CENT"}
ids = np.load(file("T", "-ids.npy"))
x, y = ids % 1920, ids // 1920
central = (x >= 1000) & (x < 1140) & (y >= 740) & (y < 765)
assert central.sum() == 3500
for r in d["runs"].values():
    r["outer"] = (r["wet"] * len(ids) - r["tea"]["avg"] * 3500) / (len(ids) - 3500)
d["box"] = [int(np.ptp(a)) + 1 for a in (x, y)]
assert len(np.unique(ids)) == len(ids)
file("audit", ".json").write_text(json.dumps(d, indent=2, allow_nan=False))
