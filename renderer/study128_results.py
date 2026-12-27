"""Independent FHD reductions. Raw frames only for radiometry. No RGB clipping."""

import json
import numpy as np
from study128_display import folder, XYZ, ref

BOXES = {
    "wax shadow": (926, 596, 984, 620),
    "lit wood": (927, 536, 985, 550),
    "teapot": (1264, 560, 1395, 634),
    "liquid": (1018, 742, 1130, 768),
    "bread": (416, 780, 524, 849),
    "shadow": (1689, 757, 1835, 815),
    "background": (101, 126, 381, 284),
}
SCENES = ["cafe-off", "cafe-point", "cafe", "cafe-small"]


def read(k):
    return json.loads((folder / (k + ".json")).read_text())


def reduce_frames(k, n, y):
    lines = []
    boxes = []
    for i in range(n):
        a = np.load(folder / f"{k}-pass-{i:03d}.npy", mmap_mode="r")
        assert a.shape == (1080, 1920, 3)
        boxes.append([np.mean(a[t:b, l:r] @ y) for l, t, r, b in BOXES.values()])
        lines.append((a[554:674, 926:984] @ y).mean(1))
    return np.array(lines), np.array(boxes)


def distance(row):
    # Intersect the pinhole central rays with z=0, in metres.
    o = np.array([0.264, -0.834, 0.36])
    f = np.array([-0.008, -0.01, 0.119]) - o
    f /= np.linalg.norm(f)
    side = np.cross(f, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, f)
    scale = np.tan(np.radians(47.6 * 0.5)) / 960.0
    d = f + side * (955.0 - 960.0) * scale + up * (540.0 - row) * scale
    return o - d * (o[2] / d[2])


def crossings(v):
    # Width of the first descending transition after y=580. Pixel centres.
    y = np.arange(554, 674) + 0.5
    a = np.convolve(v, np.ones(5) / 5, mode="same")
    lo = v[(y >= 642) & (y < 658)].mean()
    hi = v[(y >= 575) & (y < 585)].mean()
    amp = hi - lo
    if amp <= 0:
        return np.array([np.nan] * 4)
    rel = (a - lo) / amp
    x = []
    for t in [0.9, 0.1]:
        ix = np.flatnonzero((y[:-1] > 580.0) & (y[:-1] < 662.0) & (rel[:-1] >= t) & (rel[1:] < t))
        if len(ix) == 0:
            return np.array([np.nan] * 4)
        i = ix[0]
        x.append(float(y[i] + (t - rel[i]) / (rel[i + 1] - rel[i])))
    return np.array([*x, x[1] - x[0], np.linalg.norm(distance(x[1]) - distance(x[0])) * 1000])


def measure():
    meta = [read(k) for k in SCENES]
    for key in (
        "width",
        "seed",
        "blocks",
        "spp",
        "depth",
        "layout",
        "aperture",
        "focus",
        "yaw",
        "hdri",
        "lux",
        "wood",
        "tilt",
    ):
        assert len(set(m[key] for m in meta)) == 1, key
    assert meta[0]["off"] and meta[1]["source"] == "point-zoned" and meta[2]["source"] == "zoned"
    n = meta[0]["blocks"]
    rng = np.random.default_rng(128)
    draws = rng.integers(0, n, (1500, n))
    white = np.load(folder / "path-soot-0.0-white.npy")
    y = XYZ[1] * (683 * ref["CIE"][:, 1].sum()) / (white @ XYZ[1]).mean()
    line, box = [np.array(z) for z in zip(*[reduce_frames(k, n, y) for k in SCENES])]
    means = box.mean(1)
    se = box.std(1, ddof=1) / np.sqrt(n)
    assert np.max(se[:, list(BOXES).index("background")]) < 0.001
    result = dict(
        names=SCENES,
        regions=BOXES,
        cd_m2=means.tolist(),
        se=se.tolist(),
        seconds=[sum(m["seconds"]) for m in meta],
        transition={},
        lines=line.mean(1).tolist(),
        y_start=554,
    )
    for name, u, v in zip(BOXES, means.T, se.T):
        print(name, "cd/m2", *(f"{value:.6f} ({sd:.6f})" for value, sd in zip(u, v)))
    assert meta[3]["source_scale"] == 1 / 16
    for idx in (1, 2, 3):
        diff = line[idx] - line[0]
        c = crossings(diff.mean(0))
        sim = np.array([crossings(row) for row in diff[draws].mean(axis=1)])
        valid = np.isfinite(sim).all(1)
        confidence = np.percentile(sim[valid], [2.5, 97.5], axis=0)
        print(
            SCENES[idx],
            "y90, y10, width px, mm",
            np.round(c, 4),
            "valid",
            valid.sum(),
            "95% boot width px",
            confidence[:, 2],
        )
        result["transition"][SCENES[idx]] = dict(
            values=c.tolist(), interval95=confidence.tolist(), accepted=int(valid.sum())
        )
        assert valid.mean() > 0.90 and c[2] > 0
    assert result["transition"]["cafe-point"]["values"][2] < result["transition"]["cafe"]["values"][2]
    assert result["transition"]["cafe-small"]["values"][2] < result["transition"]["cafe"]["values"][2]
    return result


def probes():
    out = {}
    previous = {}
    baseline = {}
    for k in SCENES + ["cafe-edges", "cafe-glaze", "cafe-fine"]:
        if not (folder / f"{k}-develop.json").exists():
            continue
        m = read(k)
        d = read(k + "-develop")
        x = np.load(folder / f"{k}-mean.npy", mmap_mode="r")
        a, b = [np.load(folder / f"{k}-{s}.npy", mmap_mode="r") for s in "ab"]
        # Each split and the joint mean were rounded independently to float32.
        # Use the local sum of magnitudes in case signed RGB channels cancel.
        assert np.isfinite(x).all() and a.dtype == b.dtype == x.dtype == np.float32
        bound = np.finfo(x.dtype).eps * (abs(a) + abs(b)) + np.finfo(x.dtype).tiny
        assert np.all(abs(x - (a + b) * 0.5) <= bound), k
        stats = {
            "spp": m["blocks"] * m["spp"],
            "seconds": sum(m["seconds"]),
            "raw_half_delta": d["split_abs_code_raw"],
            "display_half_delta": d["split_abs_code_optix"],
        }
        # Reproducible detail and noise estimates on unsmoothed linear halves.
        for region, crop in {
            "edge": (1594, 504, 1743, 695),
            "rim": (922, 672, 1229, 796),
            "tea": (1018, 742, 1130, 768),
            "linen": (145, 714, 415, 1024),
        }.items():
            l, t, r, bt = crop
            u, v = [im[t:bt, l:r] @ XYZ[1] for im in (a, b)]
            if k.startswith("cafe-") and region in baseline:
                f, g = baseline[region]
                stats[region + "_change_pct"] = (
                    100 * np.sqrt(max(0, ((u - f) * (v - g)).mean())) / ((f + g) * 0.5).mean()
                )
            if k in ["cafe", "cafe-edges", "cafe-glaze", "cafe-fine"]:
                if region in previous:
                    f, g = previous[region]
                    stats[region + "_step_pct"] = (
                        100 * np.sqrt(max(0, ((u - f) * (v - g)).mean())) / ((f + g) * 0.5).mean()
                    )
                previous[region] = (u, v)
                if k == "cafe":
                    baseline[region] = (u, v)
        print(k, *(str(key) + "=" + str(round(float(val), 4)) for key, val in stats.items()))
        out[k] = stats
    return out


if __name__ == "__main__":
    results = measure()
    results["quality"] = probes()
    (folder / "comparisons.json").write_text(json.dumps(results, indent=2))
    profiles = dict(lines=np.round(results["lines"], 7).tolist())
    (folder / "profiles.js").write_text("window.studyProfiles=" + json.dumps(profiles) + ";\n")
