"""Display-domain comparisons only. Reference JPEGs are different physical candles."""

import argparse
import hashlib
import json
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image
from study128_display import folder, XYZ, adapt
from study128_fetch import base

photos = {
    "Candle_flame_closeup.jpg": (
        "f/ff",
        "a72d5d9b4acb5a3521a1c22a390d9ac1c481e22056c5bf65991d6c159b13eb7b",
    ),
    "Candle_wick_and_flame_closeup.jpg": (
        "6/65",
        "9d0ec02e040bec6ec8e7cb64efa8c07f58bd2d2168bdab2d51b820bda07f2621",
    ),
}


def photo(file, fetch):
    path = base / file
    if not path.is_file() and fetch:
        url = "https://upload.wikimedia.org/wikipedia/commons/" + photos[file][0] + "/" + file
        with urlopen(
            Request(
                url,
                headers={"User-Agent": "led-research/1.0 (https://github.com/lagmajin/led-research)"},
            ),
            timeout=60,
        ) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != photos[file][1]:
            raise ValueError(file)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if not path.exists():
        return
    if hashlib.sha256(path.read_bytes()).hexdigest() != photos[file][1]:
        raise ValueError(path)
    return path


def profile(path, anchor):
    # Manual landmarks: wick foot (x,y) and diameter d of straight part of wax.
    # Keep the common analysis window inside each image.
    x, y, d = anchor
    a = np.array(Image.open(path).convert("RGB"), np.float32)
    u = (np.arange(a.shape[1]) + 0.5 - x) / d
    v = (y - np.arange(a.shape[0]) - 0.5) / d
    a = a[:, abs(u) < 0.34]
    u = u[abs(u) < 0.34]
    luma = a @ np.float32(XYZ[1])

    def region(lo, hi, left, right):
        return luma[(v >= lo) & (v < hi)][:, (u >= left) & (u < right)]

    stats = {}
    for threshold in [235, 245, 250]:
        # Suppress the cooler window by requiring a bright red channel too.
        ok = (
            (a[:, :, 0] >= threshold) & (a[:, :, 1] >= 200) & (v[:, None] >= 0.19) & (v[:, None] <= 1.75)
        )
        widths = ok.sum(axis=1) / d
        rows = widths > 0.025
        assert rows.any()
        if threshold == 245:
            stats["top_in_D"] = float(v[rows].max())
            stats["white_core_percent"] = float(100 * np.mean(a[ok].min(axis=1) >= 245))
            # Offset of the bright mass from the centre of the wick.
            stats["centroid_offset_D"] = float(np.mean(np.broadcast_to(u, ok.shape)[ok]))
        stats[f"width_D_{threshold}"] = float(np.max(widths))
    # Y' in 8-bit display codes, not luminance. Check sensitivity to the origin.
    xs = np.array([np.median(region(0.042 + dy, 0.13 + dy, -0.046, 0.046)) for dy in [-0.02, 0, 0.02]])
    stats.update(wick_median_code=float(xs[1]), wick_perturbed_range=[float(xs.min()), float(xs.max())])
    hi = float(np.median(region(-0.24, -0.14, -0.22, 0.22)))
    low = float(np.median(region(-0.63, -0.53, -0.22, 0.22)))
    stats.update(wax_upper=hi, wax_lower=low, wax_ratio=low / hi)
    return stats


def xyz_error():
    # Directly measure the input clamp before any filtering, then OptiX residuals.
    # Fixed ROI just above the wax, avoiding silhouette changes due to the lens.
    raw = np.load(folder / "macro-field-mean.npy")
    matrix = adapt(4400)
    wide = np.array(
        [[0.627404, 0.329282, 0.043314], [0.069097, 0.919540, 0.011363], [0.016391, 0.088013, 0.895596]]
    )
    roi = np.s_[647:658, 859:909]
    rgb = raw[roi] @ matrix.T
    power = lambda x: float(np.mean(x @ XYZ[1]))
    orig = power(rgb)
    clipped = power(np.maximum(rgb @ wide.T, 0.0) @ np.linalg.inv(wide).T)
    scenes = {}
    for name in ["macro-field", "macro-field-xyz"]:
        val = np.load(folder / (name + "-display-linear.npy"), mmap_mode="r")[roi]
        scenes[name] = power(val) / orig
    return dict(wide_clamp_ratio=clipped / orig, filtered=scenes)


def compare(raw1, raw2):
    # Physical image-space differences. This is not paired with the reference JPEG.
    images = [np.load(folder / (k + "-mean.npy"), mmap_mode="r") for k in (raw1, raw2)]
    out = {}
    for name, roi in {
        "body": np.s_[767:920, 764:1009],
        "core": np.s_[584:695, 812:954],
        "flame": np.s_[117:585, 727:1009],
    }.items():
        a, b = [j[roi] @ XYZ[1] for j in images]
        out[name] = {
            "relative_signed_Y_percent": float(100 * (b - a).sum() / a.sum()),
            "relative_L1_Y_percent": float(100 * abs(b - a).sum() / a.sum()),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    table = {}
    for name in photos:
        ref = photo(name, args.fetch)
        if ref and name == "Candle_flame_closeup.jpg":
            table["Domdomegg"] = profile(ref, (1682, 1586, 780))
    for k, setup in [
        ("macro-base-xyz", (885, 686, 340)),
        ("macro-field-xyz", (885, 686, 340)),
        ("macro-still", (885, 710, 345)),
        ("macro-bent", (885, 710, 345)),
        ("macro-narrow", (885, 710, 345)),
    ]:
        if (folder / (k + "-photo.png")).exists():
            table[k] = profile(folder / (k + "-photo.png"), setup)
    extra = {"clamp": xyz_error(), "soot to zoned": compare("macro-base", "macro-field")}
    if "macro-bent" in table:
        extra["straight to bent"] = compare("macro-still", "macro-bent")
    for k, v in table.items():
        print(
            k,
            " ".join(
                f"{v[t]:.4f}"
                for t in (
                    "width_D_245",
                    "top_in_D",
                    "white_core_percent",
                    "wick_median_code",
                    "wax_ratio",
                )
            ),
            v["wick_perturbed_range"],
        )
    print(extra)
    (folder / "photo-metrics.json").write_text(json.dumps({"photos": table, **extra}, indent=2))
