"""Assemble independent passes, preserve HDR, show raw and OptiX denoised views."""

from pathlib import Path
import sys, tempfile, time, json

sys.path.insert(0, str(Path(tempfile.gettempdir()) / "mitsuba-rgltest"))
import numpy as np
import mitsuba as mi
from eye import write_png
from tube_hdr import pixels

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
out = root / "output108-view"
out.mkdir(exist_ok=True)
summary = {}
for mode in ("sodium", "white"):
    src = root / f"output108-{mode}-high"
    stack = np.stack([np.load(src / f"pass-{i}.npy") for i in range(11101, 11105)])
    assert stack.shape == (4, 1080, 1920, 3) and np.isfinite(stack).all()
    raw = np.mean(stack, axis=0, dtype=np.float64).astype("float32")
    # Preserve negative linear sRGB values in the diagnostic file.
    mi.Bitmap(raw).write(str(out / f"{mode}.exr"))
    np.save(out / f"{mode}.npy", raw)
    write_png(out / f"{mode}-raw.png", pixels(raw, 800))
    start = time.perf_counter()
    denoiser = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
    # Map negative linear sRGB to the nonnegative gamut while preserving Y.
    luminance = np.maximum(
        raw @ np.array([0.2126729, 0.7151522, 0.0721750], dtype="f"), 0
    )
    diff = raw - luminance[:, :, None]
    limit = np.where(diff < 0, luminance[:, :, None] / np.maximum(-diff, 1e-30), np.inf)
    t = np.minimum(1, np.min(limit, axis=2))
    safe = np.maximum(luminance[:, :, None] + t[:, :, None] * diff, 0).astype("float32")
    denoised = np.asarray(denoiser(mi.Bitmap(safe * 1000))).astype("float32") / 1000
    write_png(out / f"{mode}-denoised.png", pixels(denoised, 800))
    lum = stack @ np.array([0.2126729, 0.7151522, 0.0721750])
    stderr = np.std(lum, axis=0, ddof=1) / 2
    summary[mode] = {
        "spp": 16384 if mode == "sodium" else 8192,
        "number_of_independent_passes": 4,
        "stderr_luminance_rms": float(np.sqrt(np.mean(stderr**2))),
        "stderr_luminance_p95": float(np.percentile(stderr, 95)),
        "denoise_s": time.perf_counter() - start,
        "negative_rgb_fraction": float(np.mean(np.any(raw < 0, axis=-1))),
    }
    print(mode, summary[mode], flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
(out / "index.html").write_bytes((root / "sodium108_view.html").read_bytes())
