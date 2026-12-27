"""Offline before/after wipe for FHD images. No network needed."""

import json
from pathlib import Path
import numpy as np
from PIL import Image

out = Path(__file__).resolve().parent / "output141"
for file in out.glob("*_*.png"):
    assert Image.open(file).size == (1920, 1080)
a = np.loadtxt(out / "audit.csv", delimiter=",")
assert len(a) == 216
panel = (out.parent / "lightlab/panel.html").read_text(encoding="utf8")
page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
(out / "index.html").write_text(
    page.replace("/*DATA*/", json.dumps(a.tolist())).replace(
        "/*STYLE*/", panel.split("<style>")[1].split("</style>")[0]
    ),
    encoding="utf8",
)
grid = Image.new("RGB", (1080, 606))
for j, h in enumerate([9, 14]):
    for i, k in enumerate(["base", "splitGain"]):
        grid.paste(
            Image.open(out / f"{k}_12_{h}.png").resize((540, 303), Image.Resampling.LANCZOS),
            (540 * i, 303 * j),
        )
grid.save(out / "comparison.jpg", quality=92)
