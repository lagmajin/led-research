"""Optical sensitivity cases on a fixed HDR. No inpainting or additive glow."""

import json
import argparse
import numpy as np
from study128_display import save, XYZ, folder
from study128_develop import encoded, to_img
import camera103 as camera


def optics(name):
    meta = json.loads((folder / f"{name}-develop.json").read_text())
    linear = np.load(folder / f"{name}-display-linear.npy")
    k = camera.kernels()
    k[1] = k[0]  # 630 nm PSFs, achromatic proxy. No blue-channel measurement.
    assert np.allclose(k.sum((-1, -2)), 1.0)
    assert np.max(abs(camera.measured(np.ones((108, 192, 3), np.float32), k) - 1.0)) < 1e-5
    # Use a single channel-independent convolution to commute with adaptation.
    core = camera.measured(linear, k)
    veil = camera.veil(core)
    total = (linear @ XYZ[1]).sum()
    result = {}
    for suffix, a in [("ideal", linear), ("psf", core), ("veil", veil)]:
        codes = encoded(a, meta["ev"], 0, meta["film"])
        save(name + "-" + suffix, to_img(codes))
        lum = codes @ XYZ[1]
        result[suffix] = dict(
            energy_ratio=float((a @ XYZ[1]).sum() / total),
            mean_code=float(255 * lum.mean()),
            almost_white_pct=float((codes.min(2) >= 245 / 255).mean() * 100.0),
        )
        if name.startswith("macro-"):
            from study128_review import profile

            result[suffix].update(profile(folder / (name + "-" + suffix + ".png"), (885, 710, 345)))
        print(
            name,
            suffix,
            "frame ratio %.7f, mean %.3f, near white %.4f%%"
            % (
                result[suffix]["energy_ratio"],
                result[suffix]["mean_code"],
                result[suffix]["almost_white_pct"],
            ),
            result[suffix].get("wick_median_code", ""),
        )
    assert abs(result["psf"]["energy_ratio"] - result["veil"]["energy_ratio"]) < 2e-6
    (folder / (name + "-optics.json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    for n in p.parse_args().names:
        optics(n)
