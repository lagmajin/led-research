from pathlib import Path
import runpy
from PIL import Image, ImageDraw, ImageFont

p = Path(__file__).resolve().parents[1] / "experiments/radiometry/202-cone"
v = runpy.run_path(str(p / "check.py"))
im = Image.new("RGB", (960, 780), "#101b2b")
d = ImageDraw.Draw(im)


def label(x, y, t, size=17, c="#dee7f3", a="lm"):
    d.text(
        (x, y),
        t,
        font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size),
        fill=c,
        anchor=a,
    )


label(32, 36, "Direct illuminance ratio    /    Seat 2 ÷ Seat 1", 28)
label(32, 80, "Observed minus modelled background", 19, "#67dbc5")
label(485, 80, "Range for a shared window transmission", 19, "#ffba70")
for j in range(9):
    x = 190 + 88 * j
    d.line((x, 129, x, 732), fill="#28364b")
    label(x, 112, f"{j / 10:.1f}", 16, a="mm")
for j, ((day, h), r, l, u) in enumerate(
    zip(v["s"][v["sel"], :2], v["ratio"](v["T"]), v["lo"], v["hi"])
):
    y = 149 + j * 28
    m = round(h * 60)
    label(30, y, f"Mar {day:02.0f}   {m // 60:02}:{m % 60:02}")
    x = 190 + 880 * r
    d.line((x, y, 190 + 880 * l, y), fill="#718196", width=2)
    d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#67dbc5")
    d.rectangle((190 + 880 * l, y - 6, 190 + 880 * u, y + 6), fill="#ffba70")
label(
    32,
    755,
    "March 2020 CET    /    Full solar disk visible at both seats    /    Stable DNI",
    16,
    "#9fb3c9",
)
im.save(p / "ratio.png")
