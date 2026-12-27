"""Optional plot with Pillow. Run after check.py."""

from check import *
from PIL import Image, ImageDraw, ImageFont

im = Image.new("RGB", (1220, 515), "#f7f8fb")
p = ImageDraw.Draw(im)


def label(x, y, text, size=18, color="#193447", anchor="la"):
    p.text(
        (x, y),
        text,
        fill=color,
        font=ImageFont.truetype("meiryo.ttc", size),
        anchor=anchor,
    )


blue, orange, green = "#145f97", "#bd492e", "#027767"
label(36, 18, "3月17日　席2の太陽可視率", 24)
label(640, 18, "別6日の照度誤差（平均絶対誤差）", 24)
for j in range(5):
    y = 395 - j * 72
    p.line((88, y, 572, y), fill="#ced7e1")
    label(79, y, f"{25 * j}%", 16, anchor="rm")
for t in range(-180, 181, 60):
    x = 330 + t * 242 / 180
    label(x, 415, str(t), 16, anchor="mm")
p.line((330, 107, 330, 395), fill="#8295a6")
for j, c, txt in [(1, orange, "−10 mm"), (0, blue, "基準"), (2, green, "＋10 mm")]:
    p.line(
        [
            (330 + t * 242 / 180, 395 - v * 288)
            for t, v in zip(sec, V[j, pick, :].ravel())
        ],
        fill=c,
        width=4,
    )
    label([290, 112, 423][j], 68, txt, 18, c)
label(330, 462, "15時48分からの経過秒数", 18, anchor="mm")
for i, (txt, z) in enumerate(
    [("影の通過  6点", test & cross), ("その他  37点", test & ~cross)]
):
    y = 81 + 190 * i
    label(640, y, txt, 19)
    for j, name in enumerate(["基準", "太陽位置のみ", "気象のみ", "両方"]):
        val = abs(ablate[z, j] - a[z, 3]).mean()
        Y = y + 50 + 32 * j
        label(640, Y, name, 16, anchor="lm")
        x = 773 + val * 0.105
        p.rectangle((773, Y - 10, x, Y + 10), fill=[blue, orange, green, "#637589"][j])
        label(x + 8, Y, f"{val:,.0f} lx", 16, anchor="lm")
label(640, 467, "各補正は対象の時刻を30秒進めた場合", 16)
im.save(Path(__file__).with_name("phase.png"))
