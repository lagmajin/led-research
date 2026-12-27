"""Summaries before quantization of raw radiometry and after 8-bit SDR encoding."""

import json
import numpy as np
from PIL import Image
from study128_fidelity import read, load
from study128_display import folder, XYZ


def measure():
    regions = {
        "tea": (1000, 740, 1140, 765),
        "glint": (1146, 738, 1180, 768),
        "metal": (1160, 951, 1305, 1005),
        "wall": (240, 120, 460, 330),
    }
    names = ["cafe-ch-test", "t130-tea", "t130-silver", "t130-light", "t130-combined"]
    record = {"regions": regions, "captures": {}, "geometry": read("geometry130"), "curves": {}}
    ref = read(names[0])
    for name in names:
        cfg = read(name)
        for k in ref:
            if k not in ("name", "seconds", "setup"):
                assert ref[k] == cfg[k], k
        img = np.array(Image.open(folder / (name + "-photo.png")))
        a, b = [load(name + "-" + k) for k in ("a", "b")]
        assert a.shape == b.shape == img.shape == (1080, 1920, 3)
        d = {"seconds": sum(cfg["seconds"]), "blocks": cfg["blocks"], "spp": cfg["spp"]}
        for key, (x, y, r, t) in regions.items():
            roi = np.s_[y:t, x:r]
            u, v = [k[roi] @ XYZ[1] for k in (a, b)]
            avg = (u + v) / 2
            l = img[roi] @ XYZ[1]
            d[key] = dict(
                mean=float(avg.mean()),
                split=float(abs(u - v).mean() / avg.mean() * 100),
                lo=float(np.percentile(l, 10)),
                hi=float(np.percentile(l, 90)),
                tail=float(np.percentile(l, 99)),
            )
        record["captures"][name] = d
    for name in (names[0], names[-2], names[-1]):
        record["curves"][name] = read(name + "-curve")
    record["patch"] = sum(read("t130-patch")["seconds"])
    record["ablation"] = {}
    for name in ("t130-patch", "t130-dark"):
        meta = read(name)
        assert meta["seed"] == 65120 and meta["spp"] == 256 and meta["off"] == (name == "t130-dark")
        roi = np.s_[68:93, 88:228]
        rows = np.array([load(f"{name}-pass-{i:03d}")[roi] @ XYZ[1] for i in range(32)])
        a, b = rows[::2].mean(0), rows[1::2].mean(0)
        v = (a + b) * 0.5
        record["ablation"][name] = dict(
            mean=float(v.mean()),
            split=float(100 * abs(a - b).mean() / v.mean()),
            top10=float(100 * np.sort(v.ravel())[-10:].sum() / v.sum()),
        )
    for name in ("t130-detail-old", "t130-detail"):
        c = read(name)
        assert c["detail"] and c["blocks"] == 24
        record[name] = sum(c["seconds"])
    (folder / "table130.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


if __name__ == "__main__":
    measure()
