from pathlib import Path
import runpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = Path(__file__).resolve().parents[1] / "experiments/radiometry/187-altitude"
a = runpy.run_path(str(p / "check.py"))
img = Image.new("RGB", (1150, 560), "#f5f6fa")
g = ImageDraw.Draw(img)


def text(x, y, t, size=18, color="#183049"):
    g.text(
        (x, y),
        t,
        font=ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", size),
        fill=color,
    )


blue = "#1065a9"
orange = "#c95028"
text(40, 18, "太陽高度によって変わる副像候補の位置", 28)
text(42, 69, "画像中心を原点にした魚眼画像の座標。線は同一時刻の組を示す。")
for j, (x, y, title) in enumerate(
    [
        (a["xy"][a["keep"]] - a["center"], a["secondary"] - a["center"], "夕方の27組"),
        (a["x"][a["ids"]], a["y"], "昼の21組"),
    ]
):
    cx, cy = 300 + 550 * j, 322
    g.ellipse(
        (cx - 176, cy - 176, cx + 176, cy + 176),
        fill="white",
        outline="#adb8c6",
        width=2,
    )
    text(cx - 63, 104, title, 19)

    def pos(v):
        return tuple(np.array([cx, cy]) + v * 0.49)

    for s, t in zip(x, y):
        g.line([pos(s), pos(t)], "#aabac9", 2)
    for pts, col in [(x, blue), (y, orange)]:
        for z in pts:
            u, v = pos(z)
            g.ellipse((u - 4, v - 4, u + 4, v + 4), fill=col, outline="white")
    g.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#233448")
text(374, 514, "● 主像候補", 19, blue)
text(604, 514, "● 副像候補", 19, orange)
img.save(p / "comparison.jpg", quality=94, subsampling=0)
