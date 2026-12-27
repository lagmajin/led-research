"""Same-exposure, raw and denoised FHD comparisons for mixed light and ageing."""

from pathlib import Path
import sys, tempfile, time, json

sys.path.insert(0, str(Path(tempfile.gettempdir()) / "mitsuba-rgltest"))
import numpy as np
import mitsuba as mi
from PIL import Image
from tube_hdr import pixels
from eye import write_png

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
out = root / "output110-view"
out.mkdir(exist_ok=True)
cases = []
for scenario in ("mixed", "environment"):
    for method in ("baseline", "focused", "balanced", "broad"):
        folder = f"output110-{scenario}-{method}" + (
            "-corrected" if scenario == "mixed" else ""
        )
        cases.append((f"{scenario}-{method}", folder, 13001, 8))
cases.append(("mixed-baseline-time", "output110-mixed-baseline-time", 15001, 8))
cases.append(("mixed-broad-time", "output110-mixed-broad-time", 15001, 8))
for state in ("fresh", "clean200a", "dirty200a", "sox5000"):
    cases.append(("health-" + state, "output110-health-" + state, 14001, 4))
cases.append(("environment-final", "output110-environment-final", 14001, 4))
denoiser = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
meta = {}
for key, folder, seed, count in cases:
    p = root / folder
    stack = np.stack([np.load(p / f"pass-{i}.npy") for i in range(seed, seed + count)])
    assert stack.shape == (count, 1080, 1920, 3) and np.isfinite(stack).all()
    raw = stack.mean(0, dtype=np.float64).astype("float32")
    mi.Bitmap(raw).write(str(out / f"{key}.exr"))
    raw_png = pixels(raw, 800)
    write_png(out / f"{key}-raw.png", raw_png)
    y = np.maximum(raw @ np.array([0.2126729, 0.7151522, 0.072175], dtype="f"), 0)
    diff = raw - y[:, :, None]
    lim = np.where(diff < 0, y[:, :, None] / np.maximum(-diff, 1e-30), np.inf)
    t = np.minimum(1, np.min(lim, axis=2))
    safe = np.maximum(y[:, :, None] + t[:, :, None] * diff, 0).astype("float32")
    start = time.perf_counter()
    den = np.asarray(denoiser(mi.Bitmap(safe * 1000))).astype("float32") / 1000
    den_png = pixels(den, 800)
    write_png(out / f"{key}-denoised.png", den_png)
    for suff, arr in [("raw", raw_png), ("denoised", den_png)]:
        Image.fromarray(arr).crop((0, 790, 1920, 1080)).save(
            out / f"{key}-{suff}-water.png"
        )
    meta[key] = {"source": folder, "denoise_s": time.perf_counter() - start}
    print(key, meta[key], flush=True)
(out / "metadata.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
(out / "index.html").write_bytes((root / "mixture110_view.html").read_bytes())
