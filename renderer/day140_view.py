"""Local FHD review panel with the same CSV as the validation."""

from pathlib import Path
from PIL import Image
import numpy as np
import json

here = Path(__file__).resolve().parent
out = here / "output140"
a = np.loadtxt(out / "time.csv", delimiter=",")
weather = np.loadtxt(here.parent / "experiments/radiometry/140-daylight/weather.csv", delimiter=",")
panel = (here / "lightlab/panel.html").read_text(encoding="utf8")
html = (here / "day140.html").read_text(encoding="utf8")
(out / "index.html").write_text(
    html.replace("/*STYLE*/", panel.split("<style>")[1].split("</style>")[0]).replace(
        "/*DATA*/", json.dumps(np.c_[a, weather[:, 2:4]].tolist(), allow_nan=False)
    ),
    encoding="utf8",
)
grid = Image.new("RGB", (1200, 675))
for i, name in enumerate(["sky8", "sky12", "sky17", "sun16", "sky10", "sky15", "sky16", "mixed16"]):
    im = Image.open(out / (name + ".png"))
    assert im.size == (1920, 1080)
    if i < 4:
        grid.paste(im.resize((600, 337), Image.Resampling.LANCZOS), (600 * (i % 2), 338 * (i // 2)))
grid.save(out / "comparison.jpg", quality=93)
