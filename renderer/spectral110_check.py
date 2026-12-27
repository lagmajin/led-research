"""Constant-spectrum and CIE checks for the FHD spectral debug film."""

import sys, tempfile, json
from pathlib import Path
import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    tempfile.gettempdir() + "/mitsuba-rgltest",
]
import mitsuba as mi
import spectral110

mi.set_variant("cuda_ad_spectral")


def make(film):
    return mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path"},
            "sensor": {"type": "perspective", "film": film},
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
        }
    )


d = {
    "sensor": {
        "film": {
            "type": "hdrfilm",
            "width": 128,
            "height": 64,
            "pixel_format": "rgb",
            "rfilter": {"type": "gaussian"},
        }
    }
}
meta = spectral110.configure(d)
scene = make(d["sensor"]["film"])
arr = np.array(mi.render(scene, spp=2048, seed=11007))
names = scene.sensors()[0].film().base_channels()
avg = arr.mean((0, 1), dtype=np.float64)
records = {}
print("constant_spectrum SRF expected_nm measured integral_relative_error")
for label in ("band380", "band580", "fine590", "xyzY", "total"):
    i = names.index(label)
    expected = meta[label]["area_nm"]
    observed = avg[i]
    print(
        label, f"{expected:.8f}", f"{observed:.8f}", f"{observed / expected - 1:+.8f}"
    )
    records[label] = {"expected": float(expected), "observed": float(observed)}
    assert abs(observed / expected - 1) < 0.01
idx = [names.index(k) for k in names if k.startswith("band")]
err = arr[:, :, idx].sum(2, dtype=np.float64) - arr[:, :, names.index("total")]
rel = np.linalg.norm(err) / np.linalg.norm(arr[:, :, names.index("total")])
print("partition_relative_rms", f"{rel:.9g}")
assert rel < 1e-5
hdr = make(
    {
        "type": "hdrfilm",
        "width": 128,
        "height": 64,
        "pixel_format": "rgb",
        "rfilter": {"type": "gaussian"},
    }
)
rgb = np.array(mi.render(hdr, spp=2048, seed=11008)).mean((0, 1), dtype=np.float64)
xyz = avg[[names.index("xyz" + x) for x in "XYZ"]] * mi.MI_CIE_Y_NORMALIZATION
xyz2rgb = np.array(
    [
        [3.240479, -1.537150, -0.498535],
        [-0.969256, 1.875991, 0.041556],
        [0.055648, -0.204043, 1.057311],
    ]
)
converted = xyz2rgb @ xyz
diff = np.max(np.abs(converted - rgb))
print("spec_xyz_to_rgb", *(f"{x:.8f}" for x in converted))
print("independent_hdr_rgb", *(f"{x:.8f}" for x in rgb))
print("maximum_rgb_abs_diff", f"{diff:.8f}")
assert diff < 0.02

if len(sys.argv) > 1:
    payload = {
        "constant": records,
        "partition_relative_rms": float(rel),
        "spec_rgb": converted.tolist(),
        "hdr_rgb": rgb.tolist(),
        "rgb_abs_diff": float(diff),
    }
    Path(sys.argv[1]).write_bytes((json.dumps(payload, indent=2) + "\n").encode())
