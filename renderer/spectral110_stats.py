"""Check the FHD bands, source spectra and RGB against independent renders."""

from pathlib import Path
import json, sys, tempfile
import numpy as np

sys.path.insert(0, tempfile.gettempdir() + "/mitsuba-rgltest")
import mitsuba as mi
import sodium108

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
folder = root / "output110-spectral-high"
view = root / "output110-spectral-view"
names = json.loads((folder / "spectral-bands.json").read_text())["channels"]
arrays = [np.load(folder / f"pass-{i}.npy", mmap_mode="r") for i in range(16001, 16005)]
hdr = [
    np.load(root / f"output110-health-fresh/pass-{i}.npy", mmap_mode="r")
    for i in range(14001, 14005)
]
coef = np.array([0.2126729, 0.7151522, 0.0721750])
M = np.array(
    [
        [3.240479, -1.537150, -0.498535],
        [-0.969256, 1.875991, 0.041556],
        [0.055648, -0.204043, 1.057311],
    ]
)
indices = [names.index("xyz" + k) for k in "XYZ"]
bands = [names.index(k) for k in names if k.startswith("band")]
i_total = names.index("total")
num = den = 0.0
mean = np.load(view / "spectral-mean.npy", mmap_mode="r")
for y in range(0, 1080, 20):
    block = np.asarray(mean[y : y + 20])
    err = block[:, :, bands].sum(2, dtype=np.float64) - block[:, :, i_total]
    num += np.sum(err * err)
    den += np.sum(block[:, :, i_total].astype(np.float64) ** 2)
partition = float(np.sqrt(num / den))
assert partition < 1e-5
profile = json.loads((folder / "profile.json").read_text(encoding="utf8"))
sizes = [(folder / f"pass-{i}.npy").stat().st_size for i in range(16001, 16005)]
meta = {
    "spp": profile["spp"] * profile["passes"],
    "channels": len(names),
    "render_seconds": sum(profile["render_s"]),
    "raw_pass_bytes": sum(sizes),
    "mean_cube_bytes": (view / "spectral-mean.npy").stat().st_size,
}
print(
    "spectral_meta",
    meta["spp"],
    meta["channels"],
    f"{meta['render_seconds']:.6f}",
    meta["raw_pass_bytes"],
    meta["mean_cube_bytes"],
)
report = {"metadata": meta, "partition_relative_rms": partition, "regions": {}}
print("partition_relative_rms", f"{partition:.9g}")
for region, filename in [
    ("water", "water"),
    ("blue", "panel108_1"),
    ("sky", "sky"),
    ("sodium_face", "face108_0"),
    ("white_face", "face108_1"),
]:
    mask = np.load(root / f"output110-mask/{filename}.npy")
    specpass = []
    hdrpass = []
    for a, b in zip(arrays, hdr):
        xyz = a[mask][:, indices].mean(0, dtype=np.float64) * float(
            mi.MI_CIE_Y_NORMALIZATION
        )
        specpass.append((M @ xyz) @ coef)
        hdrpass.append(b[mask].mean(0, dtype=np.float64) @ coef)
    s = np.asarray(specpass)
    h = np.asarray(hdrpass)
    err = float(np.sqrt(s.var(ddof=1) / 4 + h.var(ddof=1) / 4))
    row = {
        "pixels": int(mask.sum()),
        "spectral_Y": float(s.mean()),
        "hdr_Y": float(h.mean()),
        "difference": float(s.mean() - h.mean()),
        "combined_stderr": err,
    }
    report["regions"][region] = row
    print(
        "RGB_check",
        region,
        row["pixels"],
        *(
            f"{row[k]:.9g}"
            for k in ("spectral_Y", "hdr_Y", "difference", "combined_stderr")
        ),
    )
# Direct lamp faces are black surfaces plus emitted radiation. Compare output
# band shapes to the corresponding source SPD filtered by the same triangles.
w = np.arange(380.0, 781.0)
for label, filename, keys, source in [
    (
        "sodium",
        "face108_0",
        [f"fine{i}" for i in range(584, 597)],
        sodium108.load_spectrum(),
    ),
    (
        "led",
        "face108_1",
        [f"band{i}" for i in range(380, 781, 20)],
        np.loadtxt(root / "local-data/acuvivid.csv", delimiter=","),
    ),
]:
    mask = np.load(root / f"output110-mask/{filename}.npy")
    ids = [names.index(k) for k in keys]
    obs = np.mean([a[mask][:, ids].mean(0, dtype=np.float64) for a in arrays], axis=0)
    sp = np.interp(w, source[:, 0], source[:, 1], left=0, right=0)
    expected = []
    for key in keys:
        c = int(key[4:])
        width = 1 if key.startswith("fine") else 20
        f = np.maximum(1 - np.abs(w - c) / width, 0)
        # Exact integral of the product of two linearly interpolated functions.
        expected.append(
            np.sum(
                (
                    2 * sp[:-1] * f[:-1]
                    + sp[:-1] * f[1:]
                    + sp[1:] * f[:-1]
                    + 2 * sp[1:] * f[1:]
                )
                / 6
            )
        )
    expected = np.array(expected)
    obs /= obs.sum()
    expected /= expected.sum()
    l1 = float(np.sum(np.abs(obs - expected)))
    row = {
        "bands": len(keys),
        "render_peak_nm": int(keys[int(obs.argmax())][4:]),
        "source_peak_nm": int(keys[int(expected.argmax())][4:]),
        "normalized_L1": l1,
    }
    report[label + "_shape"] = row
    print(
        "source_shape",
        label,
        row["bands"],
        row["render_peak_nm"],
        row["source_peak_nm"],
        f"{l1:.9g}",
    )
    assert row["render_peak_nm"] == row["source_peak_nm"]
    assert l1 < 0.15
(view / "validation.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
