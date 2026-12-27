"""Offline before/after wipe for FHD images. No network needed."""

import json
from pathlib import Path
import numpy as np
from PIL import Image

out = Path(__file__).resolve().parent / "output142"
for file in out.glob("*_*.png"):
    assert Image.open(file).size == (1920, 1080)
a = np.loadtxt(out / "audit.csv", delimiter=",")
a = a[a[:, 1] == 7]
t = np.loadtxt(out / "transfer.csv", delimiter=",")
extra = a[:21].copy()
extra[:, 0] = 8
extra[:, 8:] = t[:, 2:]
a = np.vstack([a, extra])
assert len(a) == 189
panel = (out.parent / "lightlab/panel.html").read_text(encoding="utf8")
page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
(out / "index.html").write_text(
    page.replace("/*DATA*/", json.dumps(a.tolist())).replace(
        "/*STYLE*/", panel.split("<style>")[1].split("</style>")[0]
    ),
    encoding="utf8",
)
grid = Image.new("RGB", (1080, 606))
for j, h in enumerate([10, 15]):
    for i, k in enumerate(["split", "perez"]):
        grid.paste(
            Image.open(out / f"{k}_{h}.png").resize((540, 303), Image.Resampling.LANCZOS),
            (540 * i, 303 * j),
        )
grid.save(out / "comparison.jpg", quality=92)
