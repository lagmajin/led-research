"""CUDA spectral test room for a low-pressure sodium-like doublet."""

import os, sys, tempfile, argparse, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.join(tempfile.gettempdir(), "mitsuba-rgltest"))
import mitsuba as mi
from sodium107_spectra import W, SODIUM, WHITE, PATCHES
from eye import write_png
from tube_hdr import pixels

mi.set_variant("cuda_ad_spectral")
T = mi.ScalarTransform4f
p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, default=Path("renderer/output107"))
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--spp", type=int, default=256)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seed", type=int, default=10701)
a = p.parse_args()
assert a.spp > 0 and a.batch > 0 and a.spp % a.batch == 0
a.output.mkdir(parents=True, exist_ok=True)


def spec(values):
    return {
        "type": "regular",
        "wavelength_min": 380.0,
        "wavelength_max": 780.0,
        "values": ", ".join(f"{v:.9g}" for v in values),
    }


def matte(values):
    return {"type": "diffuse", "reflectance": spec(values)}


def box(pos, scale, material):
    return {
        "type": "cube",
        "to_world": T.translate(pos) @ T.scale(scale),
        "bsdf": material,
    }


neutral = matte(np.full_like(W, 0.67))
dark = matte(np.full_like(W, 0.16))
scene = {
    "type": "scene",
    "integrator": {"type": "path", "max_depth": 8},
    "sensor": {
        "type": "perspective",
        "fov": 48,
        "to_world": T.look_at(
            origin=[0, -5.8, 2.5], target=[0, 0.3, 1.35], up=[0, 0, 1]
        ),
        "film": {
            "type": "hdrfilm",
            "width": a.width,
            "height": a.height,
            "pixel_format": "rgb",
            "rfilter": {"type": "gaussian"},
        },
        "sampler": {"type": "independent"},
    },
    "floor": box([0, 0, -0.1], [3.2, 3.2, 0.1], neutral),
    "wall": box([0, 2.2, 1.7], [3.2, 0.1, 1.7], neutral),
    "left": box([-3.2, 0, 1.7], [0.1, 3.2, 1.7], neutral),
    "right": box([3.2, 0, 1.7], [0.1, 3.2, 1.7], neutral),
    "backstop": box([0, 0.65, 0.42], [2.1, 0.55, 0.08], dark),
    "blocker": {
        "type": "sphere",
        "center": [0, 0.1, 0.88],
        "radius": 0.38,
        "bsdf": neutral,
    },
}
for i, (name, reflectance) in enumerate(PATCHES.items()):
    x = (i - 2) * 0.71
    scene["patch_" + name] = box(
        [x, 2.08, 1.55], [0.30, 0.025, 0.53], matte(reflectance)
    )
    scene["sphere_" + name] = {
        "type": "sphere",
        "center": [x, 0.66, 0.69],
        "radius": 0.19,
        "bsdf": matte(reflectance),
    }
# Downward emitting rectangle with neutral housing, no environment light.
scene["housing"] = box([0, 0.25, 3.23], [1.12, 0.25, 0.06], dark)


def run(name, spectrum):
    scene["lamp"] = {
        "type": "rectangle",
        "to_world": T.translate([0, 0.25, 3.15])
        @ T.rotate([1, 0, 0], 180)
        @ T.scale([1.05, 0.18, 1]),
        "emitter": {"type": "area", "radiance": spec(spectrum * 65.0)},
    }
    s = mi.load_dict(scene)
    from batch92 import render

    start = time.perf_counter()
    img = render(mi, s, a, 0)
    seconds = time.perf_counter() - start
    assert np.isfinite(img).all()
    np.save(a.output / (name + ".npy"), img)
    mi.Bitmap(img.astype("float32")).write(str(a.output / (name + ".exr")))
    write_png(a.output / (name + ".png"), pixels(img, 15.0))
    print(name, seconds, img.mean((0, 1)), flush=True)
    return seconds


times = {k: run(k, v) for k, v in [("sodium", SODIUM), ("white", WHITE)]}
(a.output / "render.json").write_text(
    json.dumps(
        {
            "width": a.width,
            "height": a.height,
            "spp": a.spp,
            "seed": a.seed,
            "time_s": times,
            "unit": "relative",
            "light": "synthetic spectra, matched CIE Y, 1 nm",
        },
        indent=2,
    ),
    encoding="utf8",
)
(a.output / "index.html").write_bytes(
    (Path(__file__).resolve().parent / "sodium107_view.html").read_bytes()
)
