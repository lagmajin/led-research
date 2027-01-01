"""Rebuild the 1920x1080 photometry chart from the exported lux table (Pillow)."""

import os
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent
data = np.loadtxt(root / "comparison.csv", delimiter=",").reshape(-1, 3, 24)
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


label(56, 54, "窓際の鉛直面照度　／　未使用日の検証", 36, bold=True)
label(
    58,
    106,
    "2020年2月   ・   27時刻 × 3席   ・   実測および予測照度（lx、対数軸）",
    21,
    muted,
)
colors = [ink, "#7988ac", orange, teal]
columns = [3, 6, 7, 13]
names = ["実測", "旧モデル 209", "固定 216", "SPA＋席別"]
for x, c, msg in zip([1010, 1175, 1410, 1620], colors, names):
    dot(x, 65, 7, c)
    label(x + 18, 65, msg, 21, c, True)
left = 133
dx = 54
X = left + (np.arange(len(days)) + 0.5) * dx
right = left + len(days) * dx
for day in dates:
    xx = X[days == day]
    line(xx.min() - dx / 2, 144, xx.max() + dx / 2 - 3, 144, muted, 2)
    label(xx.mean(), 171, "2月" + str(int(day)) + "日", 20, ink, True, "mm")
for xx, tm in zip(X, data[:, 0, 1].astype(int)):
    label(xx, 208, f"{tm // 60}:{tm % 60:02}", 14, muted, False, "mm")
label(1750, 176, "平均絶対誤差", 21, ink, True, "mm")
label(1750, 207, "27時刻  /  lx", 16, muted, False, "mm")
for seat in range(3):
    rows = data[:, seat]
    top = 237 + seat * 237
    bottom = top + 205

    def axis(v):
        return bottom - (np.log10(v) - 1.5) / 3.5 * (bottom - top)

    assert rows[:, columns].min() > 10**1.5 and rows[:, columns].max() < 1e5
    g.rectangle((left * S, top * S, right * S, bottom * S), fill="white")
    for x, row in zip(X, rows):
        if row[4] > 0:
            g.rectangle(
                ((x - dx / 2) * S, top * S, (x + dx / 2) * S, bottom * S),
                fill="#ffefdb",
            )
    for y in [100, 1000, 10000, 100000]:
        line(left, axis(y), right, axis(y), "#dce3e9")
        label(left - 10, axis(y), f"{y:,}", 15, muted, False, "rm")
    for d in dates:
        x = X[days == d][0] - dx / 2
        line(x, top, x, bottom, "#bdcbd7")
    label(27, (top + bottom) / 2, "席" + str(seat + 1), 20, ink, True)
    for x, row in zip(X, rows):
        for k, (idx, c) in enumerate(zip(columns, colors)):
            dot(x + (k - 1.5) * 10, axis(row[idx]), 5, c, "white")
    for k, idx in enumerate(columns[1:]):
        mae = np.mean(abs(rows[:, idx] - rows[:, 3]))
        label(1750, top + 45 + 56 * k, f"{mae:,.1f}", 29, colors[k + 1], True, "mm")
line(56, 966, 1864, 966, "#cad4df", 2)
label(
    58,
    1002,
    "薄橙の背景は固定216で直射が届く点。席別案は見かけの太陽位置と3月の席別実効厚を使い、反射日光の補正は固定。",
    20,
    ink,
)
label(
    58,
    1043,
    "Clotilde Pierson  /  DL_NL  /  CC BY 4.0     •     doi.org/10.5281/zenodo.5919054    ・   横軸は観測順。時間間隔は一定ではありません。",
    17,
    muted,
)
im.resize((1920, 1080), Image.Resampling.LANCZOS).save(root / "comparison.png")
