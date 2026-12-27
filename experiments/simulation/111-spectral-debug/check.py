"""NumPy validation of response partition and recorded FHD spectral checks."""

from pathlib import Path
import json
import numpy as np

grid = np.linspace(380.0, 780.0, 40001)
centers = np.arange(380.0, 781.0, 20.0)
basis = np.maximum(1 - np.abs(grid[:, None] - centers[None, :]) / 20, 0.0)
partition = np.max(np.abs(basis.sum(1) - 1))
areas = np.trapezoid(basis, grid, axis=0)
print("triangular_partition_max_abs", f"{partition:.9g}")
print("basis_areas_nm", f"{areas[0]:.6f}", f"{areas[1]:.6f}", f"{areas[-1]:.6f}")
print("edge_area_float64", repr(float(areas[0])), repr(float(areas[-1])))
assert partition < 1e-12
assert np.allclose(areas[1:-1], 20) and np.allclose([areas[0], areas[-1]], [10, 10])

d = json.loads((Path(__file__).resolve().parent / "validation.json").read_text())
m = d["metadata"]
assert m["spp"] == 4096 and m["channels"] == 39
print(
    "spectral_meta",
    m["spp"],
    m["channels"],
    f"{m['render_seconds']:.6f}",
    m["raw_pass_bytes"],
    m["mean_cube_bytes"],
)
print("partition_relative_rms", f"{d['partition_relative_rms']:.9g}")
assert d["partition_relative_rms"] < 1e-5
print("region pixels spectral_Y hdr_Y difference combined_stderr")
for name in ("water", "blue", "sky", "sodium_face", "white_face"):
    row = d["regions"][name]
    print(
        name,
        row["pixels"],
        *(
            f"{row[k]:.9g}"
            for k in ("spectral_Y", "hdr_Y", "difference", "combined_stderr")
        ),
    )
    assert row["combined_stderr"] > 0
    assert abs(row["difference"]) < 5 * row["combined_stderr"]
print("source_shape bands render_peak_nm source_peak_nm normalized_L1")
for key in ("sodium", "led"):
    row = d[key + "_shape"]
    print(
        key,
        row["bands"],
        row["render_peak_nm"],
        row["source_peak_nm"],
        f"{row['normalized_L1']:.9g}",
    )
    assert row["render_peak_nm"] == row["source_peak_nm"]
    assert row["normalized_L1"] < 0.15
constant = json.loads(
    (Path(__file__).resolve().parent / "constant-validation.json").read_text()
)
print("constant_spectrum SRF expected_nm measured integral_relative_error")
for label in ("band380", "band580", "fine590", "xyzY", "total"):
    row = constant["constant"][label]
    expected = row["expected"]
    observed = row["observed"]
    print(
        label, f"{expected:.8f}", f"{observed:.8f}", f"{observed / expected - 1:+.8f}"
    )
    assert abs(observed / expected - 1) < 0.01
print("constant_partition_relative_rms", f"{constant['partition_relative_rms']:.9g}")
print("constant_spec_xyz_to_rgb", *(f"{x:.8f}" for x in constant["spec_rgb"]))
print("constant_independent_hdr_rgb", *(f"{x:.8f}" for x in constant["hdr_rgb"]))
print("constant_maximum_rgb_abs_diff", f"{constant['rgb_abs_diff']:.8f}")
assert constant["partition_relative_rms"] < 1e-5 and constant["rgb_abs_diff"] < 0.02
