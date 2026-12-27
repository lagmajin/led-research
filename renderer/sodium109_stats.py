"""Extract fixed-region convergence statistics from saved independent FHD passes."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "experiments/simulation/109-spectral-importance/measurements.json"
mask = np.load(ROOT / "output109-mask/puddle-mask.npy")
assert mask.shape == (1080, 1920) and mask.any()
coeff = np.array([0.2126729, 0.7151522, 0.0721750])
cases = [
    ("baseline4096", "output108-sodium-v2", 11001),
    ("guided4096", "output109-guided-4096", 11001),
    ("guided_time", "output109-guided-time4352", 12001),
    ("baseline16384", "output108-sodium-high", 11101),
    ("guided16384", "output109-guided-16384", 11101),
]
result = {"water_pixels": int(mask.sum()), "image_pixels": int(mask.size), "cases": {}}
for key, directory, seed in cases:
    path = ROOT / directory
    profile = json.loads((path / "profile.json").read_text())
    frames = []
    for n in range(4):
        img = np.load(path / f"pass-{seed + n}.npy")
        assert img.shape == (1080, 1920, 3) and np.isfinite(img).all()
        frames.append(np.einsum("ijk,k->ij", img, coeff, dtype=np.float64))
    frames = np.stack(frames)
    entry = {"spp": profile["spp"] * 4, "seconds": sum(profile["render_s"])}
    for tag, selection in [("water", mask), ("other", ~mask)]:
        sample = frames[:, selection]
        gram = sample @ sample.T / sample.shape[1]
        err = np.std(sample, axis=0, ddof=1) / 2
        entry[tag] = {
            "mean": float(sample.mean()),
            "pass_means": sample.mean(axis=1).tolist(),
            "gram": gram.tolist(),
            "stderr_p95": float(np.quantile(err, 0.95)),
        }
    result["cases"][key] = entry
if DEST.exists():
    previous = json.loads(DEST.read_text(encoding="utf8"))
    if "srf_trial" in previous:
        result["srf_trial"] = previous["srf_trial"]
DEST.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf8"))
print("wrote", DEST)
