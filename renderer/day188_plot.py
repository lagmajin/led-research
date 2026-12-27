import runpy
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw

p = Path(__file__).resolve().parents[1] / "experiments/radiometry/188-series"
a = runpy.run_path(str(p / "check.py"))
img = Image.new("RGB", (1140, 565), "#f6f8fa")
g = ImageDraw.Draw(img)


def txt(x, y, t, n=18, c="#17334e"):
    g.text((x, y), t, font=ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", n), fill=c)


txt(40, 20, "太陽と同じ側・反対側に現れた輝点", 28)
txt(
    40,
    70,
    "2020年3月17日    6分間隔の天空HDR 35枚    /    主像から20 px超、放射方向から15 px未満",
    18,
)
for i in range(35):
    x = 240 + i * 24
    if i in a["both"]:
        g.rectangle((x - 12, 117, x + 12, 448), fill="#fce9ce")
    if i % 5 == 0:
        g.line((x, 118, x, 448), fill="#ced6da")
        txt(x - 24, 456, f"{(810 + 6 * i) // 60:02}:{(810 + 6 * i) % 60:02}", 16)
for k, cut in enumerate([0.4, 0.5, 0.6, 0.8]):
    y = 135 + 84 * k
    txt(32, y + 2, f"{cut:.0%}", 22)
    v = (a["p"][:, 1] == cut) & a["candidate"] & (a["perp"] < 15)
    for sign, label, c in [(1, "同じ側", "#117992"), (-1, "反対側", "#a44434")]:
        txt(115, y - 10, label, 16, c)
        for j in set(a["j"][v & (sign * a["rad"] > 0)]):
            x = 240 + 24 * int(j)
            g.ellipse((x - 7, y - 7, x + 7, y + 7), fill=c)
        y += 28
txt(
    40,
    509,
    "左端は各画像のピークに対する抽出閾値。着色範囲は40%で両側に候補がある14:54〜15:30。",
    18,
)
img.save(p / "timeline.jpg", quality=94, subsampling=0)
