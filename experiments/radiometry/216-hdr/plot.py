"""Rebuild the 1920x1080 photometry chart from the exported lux table (Pillow)."""

import os
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent
data = np.loadtxt(root / "comparison.csv", delimiter=",").reshape(-1, 3, 19)
days = data[:, 0, 0]
dates = np.unique(days)
S = 2
paper = "#f6f8fa"
ink = "#12263d"
muted = "#53677e"
teal = "#007e79"
orange = "#c85823"
im = Image.new("RGB", (1920 * S, 1080 * S), paper)
g = ImageDraw.Draw(im)


@lru_cache(None)
def font(size, bold):
    path = os.getenv(
        "PLOT_BOLD" if bold else "PLOT_FONT",
        "C:/Windows/Fonts/meiryo" + ("b" if bold else "") + ".ttc",
    )
    return ImageFont.truetype(path, size * S)


def label(x, y, msg, size=19, c=ink, bold=False, anchor="lm"):
    g.text((x * S, y * S), msg, font=font(size, bold), fill=c, anchor=anchor)


def line(x, y, u, v, c, width=1):
    g.line((x * S, y * S, u * S, v * S), fill=c, width=width * S)


def dot(x, y, r, c, outline=None):
    g.ellipse(
        ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
        fill=c,
        outline=outline,
        width=S,
    )


label(56, 54, "窓際の鉛直面照度", 39, bold=True)
label(
    58,
    108,
    "2020年3月  /  DL_NL   ・   9日間 119時刻  ×  3席   ・   単位 lx（対数軸）",
    21,
    muted,
)
for x, c, msg in [
    (1060, ink, "実測"),
    (1240, orange, "変更前"),
    (1460, teal, "変更後"),
]:
    dot(x, 66, 6, c)
    label(x + 18, 66, msg, 22, c, True)
left = 128
dx = 12.25
X = left + (np.arange(len(days)) + 0.5) * dx
right = left + len(days) * dx
split = left + (days <= 12).sum() * dx
for x, u, c, txt in [
    (left, split, muted, "校正期間"),
    (split, right, teal, "後半の評価期間"),
]:
    line(x, 152, u - 2, 152, c, 3)
    label((x + u) / 2, 179, txt, 18, c, True, "mm")
for d in dates:
    xx = X[days == d]
    label(xx.mean(), 214, str(int(d)) + "日", 16, muted, False, "mm")
label(1748, 177, "平均絶対誤差", 20, ink, True, "mm")
label(1748, 211, "後半  /  lx", 17, muted, False, "mm")
for seat in range(3):
    rows = data[:, seat]
    top = 237 + seat * 237
    bottom = top + 205

    def axis(value):
        return bottom - (np.log10(value) - 1.5) / 3.5 * (bottom - top)

    assert rows[:, [3, 10, 11]].min() > 10**1.5 and rows[:, [3, 10, 11]].max() < 1e5
    g.rectangle((left * S, top * S, right * S, bottom * S), fill="white")
    for v in [100, 1000, 10000, 100000]:
        y = axis(v)
        line(left, y, right, y, "#dce3e9")
        label(left - 10, y, f"{v:,}", 15, muted, False, "rm")
    for d in dates:
        x = X[days == d][0] - dx / 2
        line(x, top, x, bottom, teal if x == split else "#bdcbd7")
    label(29, (top + bottom) / 2, "席" + str(seat + 1), 20, ink, True)
    for idx, row in enumerate(rows):
        x = X[idx]
        line(x - 2, axis(row[10]), x + 2, axis(row[11]), "#98acba", 2)
        for col, shift, c in [(10, -2.6, orange), (11, 2.6, teal), (3, 0, ink)]:
            dot(x + shift, axis(row[col]), 3.3 if col != 3 else 3.8, c, "white")
    err = abs(rows[days > 12, 10:12] - rows[days > 12, 3, None]).mean(0)
    for k, c in enumerate([orange, teal]):
        label(1748, top + 65 + 65 * k, f"{err[k]:,.1f}", 31, c, True, "mm")
line(56, 966, 1864, 966, "#cad4df", 2)
label(
    58,
    1000,
    "横軸は測定順。日付内の欠測時間は省略。変更後は窓上部の吸収を延長し、反射日光を校正。天空は正分と6分後のHDRを補間。",
    19,
    ink,
)
label(
    58,
    1042,
    "Clotilde Pierson  /  DL_NL  /  CC BY 4.0     •     doi.org/10.5281/zenodo.5919054     •     変更後の窓領域は後半の残差を見て選んだ探索条件",
    17,
    muted,
)
im.resize((1920, 1080), Image.Resampling.LANCZOS).save(root / "comparison.png")
