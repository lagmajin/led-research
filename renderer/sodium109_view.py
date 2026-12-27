"""Make full-HD unprocessed/OptiX views, retaining linear EXR and common exposure."""

from pathlib import Path
import json, sys, tempfile, time

sys.path.insert(0, str(Path(tempfile.gettempdir()) / "mitsuba-rgltest"))
import numpy as np
import mitsuba as mi
from PIL import Image
from tube_hdr import pixels
from eye import write_png

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
out = root / "output109-view"
out.mkdir(exist_ok=True)
cases = [
    ("base4096", "output108-sodium-v2", 11001),
    ("guided4096", "output109-guided-4096", 11001),
    ("base16384", "output108-sodium-high", 11101),
    ("guided16384", "output109-guided-16384", 11101),
    ("white8192", "output108-white-high", 11101),
]
denoiser = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
meta = {}
for key, folder, seed in cases:
    p = root / folder
    stack = np.stack([np.load(p / f"pass-{i}.npy") for i in range(seed, seed + 4)])
    assert stack.shape == (4, 1080, 1920, 3) and np.isfinite(stack).all()
    raw = stack.mean(0, dtype=np.float64).astype("float32")
    mi.Bitmap(raw).write(str(out / f"{key}.exr"))
    raw_png = pixels(raw, 800)
    write_png(out / f"{key}-raw.png", raw_png)
    y = np.maximum(raw @ np.array([0.2126729, 0.7151522, 0.072175], dtype="f"), 0)
    diff = raw - y[:, :, None]
    limit = np.where(diff < 0, y[:, :, None] / np.maximum(-diff, 1e-30), np.inf)
    t = np.minimum(1, np.min(limit, axis=2))
    safe = np.maximum(y[:, :, None] + t[:, :, None] * diff, 0).astype("float32")
    start = time.perf_counter()
    den = np.asarray(denoiser(mi.Bitmap(safe * 1000))).astype("float32") / 1000
    den_png = pixels(den, 800)
    write_png(out / f"{key}-denoised.png", den_png)
    for suffix, arr in [("raw", raw_png), ("denoised", den_png)]:
        Image.fromarray(arr).crop((0, 790, 1920, 1080)).save(
            out / f"{key}-{suffix}-water.png"
        )
    meta[key] = {"denoise_s": time.perf_counter() - start, "source": folder}
    print(key, meta[key], flush=True)
(out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
(out / "index.html").write_bytes((root / "sodium109_view.html").read_bytes())
