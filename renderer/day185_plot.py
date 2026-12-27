from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import runpy

p = Path(__file__).resolve().parents[1] / "experiments/radiometry/185-ghost"
a = runpy.run_path(str(p / "check.py"))
img = Image.new("RGB", (1100, 610), "#f5f6f8")
g = ImageDraw.Draw(img)


def label(x, y, t, size=18, c="#192c41"):
    g.text(
        (x, y), t, font=ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", size), fill=c
    )


label(36, 18, "太陽を追う輝点と、副像候補の位置関係", 29)
label(37, 69, "実写魚眼画像の座標（27組）", 19)
blue = "#1368a0"
red = "#c64e20"


def pos(z):
    return (55 + 3.15 * (z[0] - 140), 128 + 3.15 * (z[1] - 465))


for y in range(470, 591, 30):
    t = pos([0, y])[1]
    g.line((57, t, 470, t), fill="#d6dee8")
    label(14, t - 10, str(y), 14)
for x in range(150, 251, 25):
    label(pos([x, 0])[0] - 12, 532, str(x), 14)
for x, y in zip(a["x"], a["y"]):
    g.line([pos(x), pos(y)], "#92a5b9", 2)
for key, col in [("x", blue), ("y", red)]:
    for z in a[key]:
        x, y = pos(z)
        g.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col, outline="white")
label(65, 565, "● 主像候補", 17, blue)
label(233, 565, "● 副像候補", 17, red)
label(545, 69, "半径18 pxの置換による平均絶対誤差の変化", 19)
label(545, 112, "← 改善　　　　　　　　　　　悪化 →", 17)
delta = (a["err"][:, 2] - a["err"][:, 0]).mean(0)
for i, v in enumerate(delta):
    y = 195 + i * 95
    label(542, y - 13, f"席 {i + 1}")
    x = 765 + v * 2.65
    col = red if v > 0 else blue
    g.rectangle((min(x, 765), y - 15, max(x, 765), y + 15), fill=col)
    label(x + 8 if v > 0 else 782, y - 13, f"{v:+.1f} lx", 17, col)
g.line((765, 155, 765, 433), fill="#536982", width=2)
label(545, 470, "太陽周囲8°を補間した条件で比較。", 17)
label(545, 505, "副像候補は同じ高度の中央値に置換し、", 17)
label(545, 540, "天空の水平照度を再正規化した。", 17)
img.save(p / "comparison.jpg", quality=94, subsampling=0)
