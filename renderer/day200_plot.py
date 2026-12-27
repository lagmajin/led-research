from pathlib import Path
import runpy
from PIL import Image, ImageDraw, ImageFont

p = Path(__file__).resolve().parents[1] / "experiments/radiometry/200-influence"
ctx = runpy.run_path(str(p / "check.py"))
im = Image.new("RGB", (1000, 630), "#111d2c")
d = ImageDraw.Draw(im)


def label(x, y, s, size=19, color="#ebf1fb", anchor="lm"):
    d.text(
        (x, y),
        s,
        font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size),
        fill=color,
        anchor=anchor,
    )


label(32, 38, "Seat 2   /   11 March 2020", 30)
label(32, 81, "Change in absolute error (lx)     |     negative = improved", 21)
label(820, 81, "Sum if omitted", 19)
d.line((454, 108, 454, 568), fill="#6c8094")
for i, (t, x) in enumerate(zip(ctx["minutes"], ctx["new"])):
    y = 128 + 41 * i
    label(32, y, f"{t // 60:02}:{t % 60:02}")
    c = "#ffab76" if x > 0 else "#58d3bf"
    end = 454 + x * 0.29
    d.rectangle((min(454, end), y - 10, max(454, end), y + 10), fill=c)
    label(end + (9 if x > 0 else -9), y, f"{x:+.1f}", 18, c, "lm" if x > 0 else "rm")
    v = ctx["new"].sum() - x
    label(935, y, f"{v:+.1f}", 19, "#58d3bf" if v < 0 else "#cad5e4", "rm")
label(
    32,
    595,
    "CET    /    4 seeds, 524288 spp each    /    Sum of all changes   +549.0 lx",
    19,
    "#b4c5da",
)
im.save(p / "influence.png")
