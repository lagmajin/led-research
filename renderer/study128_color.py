"""Display-referred test, with fixed middle grey. No change to source radiometry.
Requires the ACES 2.0 CG config embedded in opencolorio 2.6.0.
"""

import sys, json, time, argparse
from pathlib import Path
import numpy as np
from study128_display import XYZ, folder, save
from study128_develop import encoded, to_img, mi
from study128_fidelity import CROPS

try:
    import PyOpenColorIO as ocio
except ImportError:
    sys.path.append(str(folder / "tools"))
    import PyOpenColorIO as ocio
CONFIG = "cg-config-v4.0.0_aces-v2.0_ocio-v2.5"
OUTPUT = "ACES 2.0 - SDR 100 nits (Rec.709)"


def transform():
    cfg = ocio.Config.CreateFromBuiltinConfig(CONFIG)
    return cfg.getProcessor(
        "Linear Rec.709 (sRGB)", "sRGB - Display", OUTPUT, ocio.TRANSFORM_DIR_FORWARD
    ).getDefaultCPUProcessor()


def apply(p, rgb):
    a = np.array(rgb, dtype=np.float32, order="C", copy=True)
    p.applyRGB(a)
    if not np.isfinite(a).all():
        raise ArithmeticError("Non-finite output from OCIO")
    return a


def reference_gain(p):
    # The former display compresses 0.18 by this amount when all three components agree.
    target = (0.18**1.13) / (1.0 + 0.18**1.13)
    target = 1.055 * target ** (1 / 2.4) - 0.055
    lo, hi = 0.0, 4.0
    for _ in range(27):
        g = (lo + hi) * 0.5
        if apply(p, np.full((1, 1, 3), g * 0.18)).mean() < target:
            lo = g
        else:
            hi = g
    q = np.geomspace(0.00001, 40000.0, 1024)
    c = apply(p, np.repeat(q[None, :, None], 3, axis=2))
    assert np.max(np.ptp(c, axis=2)) < 0.001 and np.all(np.diff(c.mean(axis=2)) >= -0.0001)
    assert abs(apply(p, np.full((1, 1, 3), g * 0.18)).mean() - target) < 1e-5
    return g, target


def channel_stats(c):
    floor = c.min(2) >= 245 / 255
    print("range", round(float(c.min()), 6), round(float(c.max()), 6))
    x = np.clip(c, 0.0, 1.0)
    y = x @ XYZ[1]
    rows = {}
    for k, (x0, y0, x1, y1) in {**CROPS, "foot": (781, 99, 809, 112)}.items():
        sl = np.s_[y0:y1, x0:x1]
        p = x[sl]
        h = y[sl] * 255
        magenta = np.minimum(p[..., 0], p[..., 2]) > p[..., 1] + 0.20
        rows[k] = dict(
            median=float(np.median(h)),
            std=float(np.std(h)),
            white_fraction=float(floor[sl].mean()),
            magenta_count=int(magenta.sum()),
            p95_y=float(np.percentile(h, 95)),
        )
    return rows


def evaluate(name, p, g, target):
    m = json.loads((folder / (name + "-develop.json")).read_text())
    src = np.load(folder / (name + "-display-linear.npy"))
    assert src.shape == (1080, 1920, 3)
    rec = dict(
        config=CONFIG, ocio=ocio.__version__, output=OUTPUT, gain=g, grey=target, ev=m["ev"], wb=m["wb"]
    )
    # Use the same incident image; do not sneak a different glare kernel into either version.
    scale = 75000 * 2.0 ** m["ev"]
    for tag, fun in [
        ("original", lambda: encoded(src, m["ev"], 0, True)),
        ("aces-fixed", lambda: apply(p, src * scale)),
        ("aces-grey", lambda: apply(p, src * (scale * g))),
    ]:
        t = time.perf_counter()
        result = fun()
        seconds = time.perf_counter() - t
        stats = channel_stats(result)
        rec[tag] = dict(seconds=seconds, stats=stats)
        print(
            name,
            tag,
            round(seconds, 4),
            [
                (k, round(s["median"], 2), round(s["white_fraction"] * 100, 4), s["magenta_count"])
                for k, s in stats.items()
                if k in ("image", "foot", "pot", "taper")
            ],
            flush=True,
        )
        save(name + "-" + tag, to_img(result))
    (folder / (name + "-color.json")).write_text(json.dumps(rec, indent=2))
    return rec


def raw_exr(name):
    # Signed float32 linear Rec.709 primaries in the same scale as Mitsuba's film.
    path = folder / (name + "-raw.exr")
    src = np.load(folder / (name + "-mean.npy"))
    mi.Bitmap(np.ascontiguousarray(src)).write(str(path))
    actual = np.array(mi.Bitmap(str(path)))
    err = abs(actual - src)
    print("EXR", src.dtype, actual.dtype, err.max(), src.min(), src.max())
    np.testing.assert_array_equal(actual, src)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--exr", action="store_true")
    a = parser.parse_args()
    p = transform()
    g, target = reference_gain(p)
    print("grey gain, old vs new neutral", g, target)
    for name in a.names:
        evaluate(name, p, g, target)
        if a.exr:
            raw_exr(name)
