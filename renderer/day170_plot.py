from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import runpy, numpy as np

root = Path(__file__).parents[1] / "experiments/radiometry/170-offset"
p = runpy.run_path(str(root / "check.py"), run_name="__main__")
im = Image.new("RGB", (1280, 610), "#101923")
draw = ImageDraw.Draw(im)


def label(x, y, s, size=20, color="#e2ecf5", anchor="la"):
    draw.text(
        (x, y),
        s,
        font=ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", size),
        fill=color,
        anchor=anchor,
    )


label(46, 23, "窓際の鉛直照度　｜　3月17日・6分間隔", 28)
colors = ["#ffffff", "#58ddc4", "#ffab64", "#b69cff"]
for i, s in enumerate(
    ["実測", "基準", "遮光幅 +10 mm", "遮光幅 +10 mm・受光器 +20 mm"]
):
    label([48, 220, 430, 750][i], 85, "●  " + s, 21, colors[i])
a = p["a"]
m = a[:, 0, 0] == 17
for j in [0, 1]:
    x0 = 105 + 610 * j
    label(x0, 137, f"席 {j + 1}　（千 lx）", 21)
    vals = np.vstack([p["Y"][m, j], p["E"][:3, m, j]]) / 1000
    top = np.ceil(vals.max() / 10) * 10
    for y in np.linspace(0, top, 6):
        py = 530 - 330 * y / top
        draw.line((x0, py, x0 + 490, py), fill="#354658")
        label(x0 - 12, py, f"{y:g}", 17, anchor="rm")
    for i, h in enumerate(a[m, 0, 1]):
        label(x0 + 70 * i, 549, f"{int(h)}:{round(h * 60) % 60:02}", 16, anchor="ma")
    for i in [2, 3, 1, 0]:
        pts = [(x0 + 70 * k, 530 - 330 * v / top) for k, v in enumerate(vals[i])]
        draw.line(pts, fill=colors[i], width=3)
        for x, y in pts:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors[i])
im.save(root / "march17.png")
