from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import runpy

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/203-footprint"
v = runpy.run_path(str(out / "check.py"))
im = Image.new("RGB", (960, 790), "#101d2e")
d = ImageDraw.Draw(im)


def label(x, y, s, size=18, col="#e1e8ee"):
    d.text(
        (x, y),
        s,
        font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size),
        fill=col,
        anchor="lm",
    )


def pt(y, z):
    return (95 + (y + 5.4) * 540, 710 - (z - 11.5) * 540)


label(35, 38, "Solar footprints   /   Exterior pane", 30)
label(35, 81, "21 clear sightlines per seat    ·    March 2020", 19)
for j in range(7):
    y = -5.4 + j * 0.2
    z = 11.5 + j * 0.2
    d.line([pt(y, 11.5), pt(y, 12.7)], fill="#26384e")
    d.line([pt(-5.4, z), pt(-4.2, z)], fill="#26384e")
    label(34, pt(y, z)[1], f"{z:.1f}")
    label(pt(y, z)[0] - 17, 736, f"{y:.1f}")
d.line([pt(-5.4, 12.4), pt(-4.5, 11.5)], fill="#a4b4c8", width=2)
for seat, col in enumerate(["#69dfce", "#ffb56f"]):
    for lo, hi in zip(v["low"][:, seat], v["high"][:, seat]):
        d.rectangle([pt(lo[0], hi[1]), pt(hi[0], lo[1])], outline=col, width=2)
    label(775, 205 + seat * 100, f"Seat {seat + 1}", 22, col)
    label(
        775,
        239 + seat * 100,
        f"{100 * v['np'].median(v['tau'][:, seat]):.1f}%  required",
        17,
    )
label(775, 439, "Line   y + z = 7 m", 17)
label(
    95,
    770,
    "Horizontal y (m)   /   Vertical z (m)     ·     Boxes bound ray intersections",
    17,
)
im.save(out / "footprints.png")
