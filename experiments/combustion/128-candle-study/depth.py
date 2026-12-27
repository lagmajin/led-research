"""Paired depth comparisons. Only NumPy and the rounded archive are needed."""

from pathlib import Path
import numpy as np, json

# Rectangles in (x0,y0,x1,y1) pixel coordinates with excluded upper bounds.
WAX = {
    "tile": (754, 32, 834, 304),
    "flame": (780, 40, 810, 105),
    "lip": (780, 112, 810, 138),
    "upper": (780, 145, 810, 180),
    "middle": (780, 180, 810, 213),
    "lower": (780, 213, 810, 269),
}
FULL = {
    "image": (0, 0, 1920, 1080),
    **WAX,
    "gilt": (925, 675, 1235, 798),
    "pot": (1281, 534, 1593, 759),
    "plate": (199, 756, 650, 941),
    "wood": (1580, 892, 1870, 1030),
    "linen": (25, 825, 170, 955),
    "wall": (200, 82, 490, 361),
}


def paired(data, groups, iterations=4096):
    # Compare ratios of means. Reuse each block index for both depths and every crop.
    ref = np.array(data["rr"]["Y"])
    assert ref.shape[1] == len(groups) and (ref > 0).all()
    rng = np.random.default_rng(35800)
    weights = rng.multinomial(len(ref), np.full(len(ref), 1.0 / len(ref)), size=iterations)
    denominator = weights @ ref
    out = {}
    for d, v in data.items():
        a = np.array(v["Y"])
        assert a.shape == ref.shape and (a > 0).all() and np.isfinite(a).all()
        base = ref.mean(0)
        diff = ref - a
        loss = 100 * diff.mean(0) / base
        se = 100 * (diff - ref * (loss / 100)).std(axis=0, ddof=1) / np.sqrt(len(ref)) / base
        boot = 100 * (weights @ diff) / denominator
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        out[d] = {
            k: dict(loss=l, se=s, low=i, high=j, mean=m)
            for k, l, s, i, j, m in zip(groups, loss, se, lo, hi, a.mean(0))
        }
    return out


def show(name, data, keys):
    print(name, "depth, region, loss %, SE, 95% percentile CI against roulette")
    metrics = paired(data, keys)
    for d, vals in metrics.items():
        if d == "rr":
            continue
        choose = list(keys) if name == "FHD" else ["tile", "flame", "lip", "upper", "middle", "lower"]
        for key in choose:
            v = vals[key]
            print(d, key, *(f"{v[k]:.7f}" for k in ("loss", "se", "low", "high")))
    return metrics


def validate(path=None):
    data = json.loads(Path(path or Path(__file__).with_name("depth.json")).read_bytes())
    assert data["version"] == 1 and data["spp"] == 32768 and data["tile_seed"] == 35800
    assert data["full_spp"] == 1536 and data["frame_seed"] == 12800
    assert data["tile_rectangles"] == {k: list(v) for k, v in WAX.items()}
    assert data["full_rectangles"] == {k: list(v) for k, v in FULL.items()}
    assert len(data["full"]["rr"]["Y"]) == 48 and len(data["tile"]["rr"]["Y"]) == 64
    costs = {}
    for k, width, height, spp in [("tile", 80, 272, 32768), ("frame", 1920, 1080, 32768)]:
        costs[k] = width * height * spp
    print(
        "crop primary samples same spp full/crop/difference/reduction %",
        costs["frame"],
        costs["tile"],
        costs["frame"] - costs["tile"],
        100 * (1.0 - costs["tile"] / costs["frame"]),
    )
    print("tile depth & seconds", [(k, round(v["seconds"], 4)) for k, v in data["tile"].items()])
    print("FHD depth & seconds", [(k, round(v["seconds"], 4)) for k, v in data["full"].items()])
    tile = show("tile", data["tile"], WAX)
    full = show("FHD", data["full"], FULL)
    assert tile["24"]["middle"]["low"] > 20 and tile["24"]["lower"]["low"] > 15
    assert tile["48"]["middle"]["low"] > 0 and tile["48"]["middle"]["high"] < tile["24"]["middle"]["low"]
    assert max(abs(v["loss"]) for v in tile["96"].values()) < 0.01
    assert max(abs(v["loss"]) for v in tile["192"].values()) < 0.01
    assert abs(full["24"]["image"]["loss"]) < 0.2 and full["24"]["middle"]["low"] > 5
    assert full["24"]["upper"]["low"] > 0
    assert abs(full["24"]["wall"]["loss"]) < 0.01
    # Truncated geometric tail and weighted roulette have different expectations.
    q = 0.94
    for d in (24, 48, 96, 192):
        lost = q**d
        assert np.isclose((1 - q) * np.sum(q ** np.arange(d)) + lost, 1.0, rtol=1e-13)
        print("geometric q=.94 depth / missed %", d, 100 * lost)
    c, p = 0.8, 0.9
    rng = np.random.default_rng(128)
    lengths = rng.geometric(1 - p, size=250000)
    estimates = (1 - c) * (1 - (c / p) ** lengths) / (1 - c / p)
    sd = estimates.std(ddof=1)
    print(
        "roulette mean / SE / mean steps", estimates.mean(), sd / np.sqrt(len(estimates)), lengths.mean()
    )
    assert abs(estimates.mean() - 1) < 5 * sd / np.sqrt(len(estimates))
    return tile, full


if __name__ == "__main__":
    validate()
