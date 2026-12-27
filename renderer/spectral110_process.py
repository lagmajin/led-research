"""Develop named FHD spectral channels, probes and independent RGB checks."""

from pathlib import Path
import json, sys, tempfile, shutil
import numpy as np
from PIL import Image

sys.path.insert(0, tempfile.gettempdir() + "/mitsuba-rgltest")
import mitsuba as mi
from tube_hdr import pixels
from eye import write_png

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
src = root / "output110-spectral-high"
out = root / "output110-spectral-view"
out.mkdir(exist_ok=True)
meta = json.loads((src / "spectral-bands.json").read_text())
names = meta["channels"]
areas = np.array([meta["bands"][k]["area_nm"] for k in names], dtype=np.float64)
passes = [np.load(src / f"pass-{i}.npy", mmap_mode="r") for i in range(16001, 16005)]
assert all(a.shape == (1080, 1920, len(names)) for a in passes)
target = np.lib.format.open_memmap(
    out / "spectral-mean.npy", mode="w+", dtype="float32", shape=passes[0].shape
)
for y in range(0, 1080, 20):
    acc = np.zeros((min(20, 1080 - y), 1920, len(names)), dtype="float64")
    for a in passes:
        acc += a[y : y + 20]
    target[y : y + 20] = (acc / 4).astype("float32")
target.flush()
assert np.isfinite(target).all()
# 20x20 spatial blocks for interactive spectra, with individual ROI means.
probe = np.empty((54, 96, len(names)), dtype="float32")
for j in range(54):
    tile = np.asarray(target[j * 20 : (j + 1) * 20]).reshape(20, 96, 20, len(names))
    probe[j] = tile.mean(axis=(0, 2), dtype=np.float64).astype("float32")
regions = {}
maskdir = root / "output110-mask"
for label, filename in [
    ("water", "water"),
    ("blue", "panel108_1"),
    ("sky", "sky"),
    ("sodium_face", "face108_0"),
    ("white_face", "face108_1"),
]:
    mask = np.load(maskdir / (filename + ".npy"))
    means = np.stack([a[mask].mean(axis=0, dtype=np.float64) for a in passes])
    regions[label] = {
        "pixels": int(mask.sum()),
        "mean": means.mean(0).tolist(),
        "stderr": (means.std(0, ddof=1) / 2).tolist(),
    }
# The CIE channels have integral weighting; multiply by Mitsuba's CIE-Y normalizer.
idx = [names.index("xyz" + k) for k in "XYZ"]
xyz = np.asarray(target[:, :, idx], dtype="float32") * float(mi.MI_CIE_Y_NORMALIZATION)
mat = np.array(
    [
        [3.240479, -1.537150, -0.498535],
        [-0.969256, 1.875991, 0.041556],
        [0.055648, -0.204043, 1.057311],
    ],
    dtype="float32",
)
rgb = xyz @ mat.T
write_png(out / "xyz-reconstructed.png", pixels(rgb, 800))
shutil.copyfile(root / "output110-view/health-fresh-raw.png", out / "reference-rgb.png")
# Shared display scale in relative spectral radiance per nm across all bands.
usable = [
    i for i, k in enumerate(names) if k.startswith("band") or k.startswith("fine")
]
scale = float(np.quantile(np.maximum(probe[:, :, usable], 0) / areas[usable], 0.995))
assert scale > 0 and np.isfinite(scale)
for k in names:
    i = names.index(k)
    channel = np.asarray(target[:, :, i], dtype="float32")
    mi.Bitmap(channel).write(str(out / (k + ".exr")))
    if i in usable:
        per_nm = np.maximum(channel, 0) / areas[i]
        intensity = np.log1p(60 * per_nm / scale) / np.log(61.0)
        Image.fromarray(np.uint8(np.clip(intensity, 0, 1) * 255 + 0.5)).save(
            out / (k + ".png"), compress_level=3
        )
    print(k, flush=True)
# The measured source curves are filtered by the same triangular responses.
import sodium108

w = np.arange(380.0, 781.0)
source_reference = {}
for label, source in [
    ("sodium_face", sodium108.load_spectrum()),
    ("white_face", np.loadtxt(root / "local-data/acuvivid.csv", delimiter=",")),
]:
    sp = np.interp(w, source[:, 0], source[:, 1], left=0, right=0)
    ref = np.zeros(len(names))
    for i, key in enumerate(names):
        if key.startswith(("band", "fine")):
            c = int(key[4:])
            width = 1 if key.startswith("fine") else 20
            response = np.maximum(1 - np.abs(w - c) / width, 0)
            ref[i] = np.sum(
                (
                    2 * sp[:-1] * response[:-1]
                    + sp[:-1] * response[1:]
                    + sp[1:] * response[:-1]
                    + 2 * sp[1:] * response[1:]
                )
                / 6
            )
    source_reference[label] = ref.tolist()
data = {
    "names": names,
    "areas_nm": areas.tolist(),
    "metadata": meta["bands"],
    "grid_width": 96,
    "grid_height": 54,
    "block_pixels": 20,
    "probe": probe.tolist(),
    "regions": regions,
    "source_reference": source_reference,
    "display_scale": scale,
    "cie_y_normalization": float(mi.MI_CIE_Y_NORMALIZATION),
}
(out / "spectral-data.js").write_bytes(
    ("window.SPECTRAL110=" + json.dumps(data, separators=(",", ":")) + ";\n").encode()
)
(out / "metadata.json").write_bytes(
    (
        json.dumps(
            {
                "names": names,
                "areas_nm": areas.tolist(),
                "grid_block": 20,
                "scale_per_nm": scale,
                "cie_y_normalization": float(mi.MI_CIE_Y_NORMALIZATION),
            },
            indent=2,
        )
        + "\n"
    ).encode()
)
(out / "index.html").write_bytes((root / "spectral110_view.html").read_bytes())
