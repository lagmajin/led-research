from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import runpy, numpy as np

root = Path(__file__).parents[1] / "experiments/radiometry/171-yaw"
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


label(46, 23, "席2の鉛直照度と受光面の回転　｜　角度は3月17日で選択", 28)
colors = ["#ffffff", "#58ddc4", "#ffab64"]
for i, s in enumerate(["実測", "公称 0°", "水平回転 +13°"]):
    label([48, 220, 430][i], 85, "●  " + s, 21, colors[i])
for j, day in enumerate([17, 7]):
    x0 = 105 + 610 * j
    label(x0, 137, f"3月{day}日　（lx）", 21)
    a = p["keys"]
    m = (a[:, 0] == day) & (a[:, 1] >= 15.9) & (a[:, 1] <= 16.5)
    vals = np.vstack([p["Y"][m], p["E"][m, 0], p["E"][m, 3]])
    top = np.ceil(vals.max() / 500) * 500
    for y in np.linspace(0, top, 6):
        py = 530 - 330 * y / top
        draw.line((x0, py, x0 + 490, py), fill="#354658")
        label(x0 - 12, py, f"{y:g}", 17, anchor="rm")
    step = 490 / (m.sum() - 1)
    for i, h in enumerate(a[m, 1]):
        label(x0 + step * i, 549, f"{int(h)}:{round(h * 60) % 60:02}", 16, anchor="ma")
    for i in [2, 1, 0]:
        pts = [(x0 + step * k, 530 - 330 * v / top) for k, v in enumerate(vals[i])]
        draw.line(pts, fill=colors[i], width=3)
        for x, y in pts:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors[i])
im.save(root / "yaw.jpg", quality=95)
