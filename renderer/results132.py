from analysis132 import read, folder, XYZ, stat
import json
import numpy as np
from PIL import Image

m = read("metrics")


def arr(name):
    return np.load(folder / f"r132-{name}.npy")


ref = [arr("ref-" + i) @ XYZ[1] for i in "ab"]
out = dict(reference=stat(*ref, np.mean(ref, axis=0)), runs=m, paths={})
for name, item in m.items():
    roi = arr(name[5:] + "-roi")
    item["tea"] = stat(*roi, ref)
    item["time"] = sum(i["seconds"] for i in item["items"])
    print(
        name,
        *[round(item["tea"][k] * 1e6, 4) for k in ("mae", "refmedian", "p99_ref", "avg", "p99")],
        round(item["frame_code"], 3),
    )
for k in "AC":
    f = np.load(folder / f"r132-events-{k}.npz")
    t = read("trace-" + k)
    z = np.load(folder / f"r132-trace-{k}.npz")
    for code in (8, 16):
        cos = z["cosines"][z["history"] == code]
        assert np.all((1.333**2 * (1 - cos * cos) >= 1) == (code == 16))
    y = {i: f[i].astype(float) @ XYZ[1] * 1e6 for i in f}
    layers = np.diff([y[i] for i in ("dry", "noentry", "noexit", "nointernal", "notir", "all")], axis=0)
    data = dict(
        counts={i: sum(v for seq, v in t["counts"].items() if i in seq) for i in "REXITF"},
        examples=t["examples"],
        n=t["n"],
        unfinished=t["unfinished"],
        water=t["first_water"],
        veto=read("events-" + k),
        total=y["all"].mean(),
        closure=abs(y["all"] - y["firstR"] - y["firstT"]).max(),
        first=y["firstR"].mean(),
        layers=layers.mean((2, 3)).tolist(),
        split=abs(layers[:, ::2].mean(1) - layers[:, 1::2].mean(1)).mean((1, 2)).tolist(),
    )
    out["paths"][k] = data
    print(k, data["counts"], data["closure"], np.mean(data["layers"], 1), data["split"])
    img = np.vstack(layers.mean(1)[[0, 2, 3, 4]])
    Image.fromarray(np.uint8(255 * np.clip(np.arcsinh(img) / np.arcsinh(20), 0, 1))).resize(
        (840, 600), 0
    ).save(folder / f"r132-path-{k}.png")
(folder / "r132-results.json").write_text(json.dumps(out, indent=2, allow_nan=False))
