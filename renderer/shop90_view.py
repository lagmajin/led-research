"""Build the street, glass detail and matched exposure comparisons."""

from pathlib import Path
import sys, tempfile, json

sys.path.insert(0, tempfile.gettempdir() + "/mitsuba-rgltest")
import mitsuba as mi
from scipy.ndimage import gaussian_filter
import numpy as np
from PIL import Image
from eye import encode

mi.set_variant("cuda_ad_spectral")
root = Path(__file__).resolve().parent
out = root / "output90-street"


def display(x):
    peak = x.max(2, keepdims=True)
    white = (peak / (peak + 24)) ** 1.45
    return (x + white * (peak - x)) / (1 + peak)


def save(name, x):
    im = Image.fromarray(encode(x, 1))
    im.save(out / (name + ".png"))
    im.resize((800, 450)).save(out / (name + "-small.png"))


def develop(folder, name, exposure):
    p = root / folder
    profile = json.loads((p / "profile.json").read_text())
    stack = np.stack([np.load(p / f"pass-{i}.npy") for i in range(9001, 9009)])
    assert stack.shape == (8, 1080, 1920, 3) and np.isfinite(stack).all()
    mi.Bitmap(stack.mean(0)).write(str(out / (name + ".exr")))
    x = np.maximum(np.sort(stack, axis=0)[1:-1].mean(0), 0) * exposure
    save(name + "-clean", display(x))
    glow = 0.945 * x
    for weight, sigma in [(0.028, 4), (0.017, 15), (0.01, 50)]:
        glow += weight * gaussian_filter(x, (sigma, sigma, 0), mode="constant")
    save(name, display(glow))
    print(name, sum(profile["render_s"]))


def compare():
    base = root / "output90-uniform"
    crops = []
    for folder in [base, out]:
        x = np.load(folder / "pass-9001.npy")
        # Linear red-channel diagnostic with identical scale, no visual-effects stage.
        crops.append(x[50:303, 654:1266, 0])
    u, b = crops
    # Same diagnostic crop and exposure for both source states.
    low = []
    for folder in [base, out]:
        data = np.load(folder / "pass-9001.npy")[50:303, 654:1266]
        low.append(display(np.maximum(data, 0) * 46))
    Image.fromarray(encode(np.vstack(low), 1)).save(out / "low.png")
    mask = u > 0.028
    ratio = b[mask] / u[mask]
    print("pixels, ratio 5/50/95", mask.sum(), np.percentile(ratio, [5, 50, 95]))
    assert len(ratio) > 100 and np.isfinite(ratio).all()
    im = np.clip(np.vstack(crops) / 0.075, 0, 1)
    Image.fromarray(np.uint8(im * 255 + 0.5)).resize(
        (1224, 1012), Image.Resampling.NEAREST
    ).save(out / "bands.png")


if __name__ == "__main__":
    develop("output90-street", "night", 1550)
    compare()
    develop("output90-counter", "counter", 950)
    (out / "viewer.html").write_text(
        """<!doctype html><meta charset=utf-8><title>OPEN | 90</title>
<style>body{background:#141315;color:#eee;text-align:center;font:16px system-ui}button,a{background:#322b28;color:#fff;border:none;padding:10px;margin:4px;cursor:pointer}img{max-width:100%;max-height:83vh}</style>
<button onclick="v.src='night.png'">街路</button><button onclick="v.src='night-clean.png'">街路・散乱なし</button>
<button onclick="v.src='counter.png'">客席</button><button onclick="v.src='counter-clean.png'">客席・散乱なし</button>
<button onclick="v.src='low.png'">低露出</button><button onclick="v.src='bands.png'">赤成分の比較</button><a href="night.exr">街路 EXR</a><a href="counter.exr">客席 EXR</a>
<p><img id="v" src="night.png"></p>低露出と赤成分の比較は上が1周期、下が0.2周期の露光平均。同じ表示倍率。放電縞の強度・間隔は仮定。</html>""",
        encoding="utf8",
    )
