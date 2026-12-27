from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import runpy, numpy as np

root = Path(__file__).parents[1] / "experiments/radiometry/172-response"
p = runpy.run_path(str(root / "check.py"), run_name="__main__")
im = Image.new("RGB", (1280, 572), "#101923")
draw = ImageDraw.Draw(im)


def label(x, y, s, size=20, color="#e2ecf5", anchor="la"):
    draw.text(
        (x, y),
        s,
        font=ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", size),
        fill=color,
        anchor=anchor,
    )


label(48, 20, "席2の受光面　｜　3月13日 15:54　直射の通過割合", 28)
a = np.load((Path(__file__).with_name("output172") / "aperture172.npy"))
for j, title in enumerate(["窓による遮蔽のみ", "縁による遮蔽のみ", "両方を通過"]):
    x = 60 + 420 * j
    val = a[j + 1] / np.maximum(a[0], 1)
    img = np.where(
        a[0, :, :, None] > 0,
        np.array([53, 70, 88]) + val[:, :, None] * [196, 134, 23],
        [16, 25, 35],
    )
    im.paste(
        Image.fromarray(img[::-1].astype("uint8")).resize(
            (320, 320), Image.Resampling.BILINEAR
        ),
        (x, 135),
    )
    label(x + 160, 87, title, 22, anchor="ma")
    label(x + 160, 474, f"{100 * a[j + 1].sum() / a[0].sum():.1f}%", 24, anchor="ma")
label(
    48,
    526,
    "黄は通過、青灰は遮蔽。半径8 mm、縁の深さ3 mmを仮定。割合は光線数で集計。",
    18,
)
im.save(root / "aperture.jpg", quality=94)
