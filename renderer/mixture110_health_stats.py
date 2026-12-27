"""Summarize paired source-health images in fixed FHD regions."""

from pathlib import Path
import numpy as np, json

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "experiments/simulation/110-mixed-wavelength/health.json"
coeff = np.array([0.2126729, 0.7151522, 0.0721750])
masks = {
    k: np.load(ROOT / f"output110-mask/{v}.npy")
    for k, v in [
        ("water", "water"),
        ("blue", "panel108_1"),
        ("sodium_face", "face108_0"),
        ("white_face", "face108_1"),
    ]
}
regions = {k: int(v.sum()) for k, v in masks.items()}
rgb = {}
meta = {}
for state in ("fresh", "clean200a", "dirty200a", "sox5000"):
    p = ROOT / f"output110-health-{state}"
    profile = json.loads((p / "profile.json").read_text(encoding="utf8"))
    assert (
        profile["spp"] == 2048 and profile["passes"] == 4 and profile["seed"] == 14001
    )
    assert profile["sampling110"] == "broad"
    images = [np.load(p / f"pass-{i}.npy") for i in range(14001, 14005)]
    assert all(a.shape == (1080, 1920, 3) and np.isfinite(a).all() for a in images)
    rgb[state] = images
    row = {"spp": 8192, "seconds": sum(profile["render_s"]), "regions": {}}
    for name, mask in masks.items():
        samples = np.stack(
            [np.einsum("ij,j->i", im[mask], coeff, dtype=np.float64) for im in images]
        )
        row["regions"][name] = {
            "mean": float(samples.mean()),
            "pass_means": samples.mean(1).tolist(),
        }
    meta[state] = row
# Same seeds make this a sensitive diagnostic, not a claim of pixelwise analytic truth.
fresh = rgb["fresh"]
clean = rgb["clean200a"]
dirty = rgb["dirty200a"]
r1 = 13194 / 16399
r2 = 11341 / 16399
ratio = (r2 - 1) / (r1 - 1)
sqerr = 0.0
sqref = 0.0
maxerr = 0.0
count = 0
for a, b, c in zip(fresh, clean, dirty):
    d = c.astype(np.float64) - (
        a.astype(np.float64) + ratio * (b.astype(np.float64) - a)
    )
    sqerr += np.sum(d * d)
    sqref += np.sum(c.astype(np.float64) ** 2)
    count += d.size
    maxerr = max(maxerr, float(np.max(np.abs(d))))
summary = {
    "region_pixels": regions,
    "cases": meta,
    "dirty_interpolated_from_paired_relative_rms": float(np.sqrt(sqerr / sqref)),
    "dirty_interpolated_from_paired_max_abs": maxerr,
    "sample_elements": count,
}
DEST.write_bytes((json.dumps(summary, indent=2) + "\n").encode())
print(
    "wrote",
    DEST,
    "paired_relative_rms",
    summary["dirty_interpolated_from_paired_relative_rms"],
    "max_abs",
    maxerr,
)
