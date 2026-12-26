"""Full-resolution paired noise and comparison with independent experiment 92."""

from view92 import show, encode, Image, mi, np, json, root
import sys
from pathlib import Path

p = Path(sys.argv[1])
run = json.loads((p / "run.json").read_text())
source = p
mode = sys.argv[2] if len(sys.argv) > 2 else "raw"
assert mode in ("raw", "spp", "time")
if mode != "raw":
    p = source / mode
    p.mkdir(exist_ok=True)
    rows = np.asarray(
        [
            [k, 16 if mode == "spp" else n, t[3] if mode == "spp" else t[n // 4]]
            for k, n, t in run["rows"]
        ]
    )
else:
    rows = np.asarray(run["rows"])
assert len(rows) == 8


def save(name, x):
    im = Image.fromarray(encode(x, 1))
    im.save(p / (name + ".png"))
    im.resize((800, 450)).save(p / (name + "-small.png"))


def rgb(f):
    assert (f[:, :, 3] > 0).all()
    return f[:, :, :3] / f[:, :, 3:]


ref = np.mean([np.load(root / f"output92-final/bench-{i}.npy") for i in range(8)], 0)
Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def rms(x):
    return float(np.sqrt(np.mean(x * x, dtype=float)))


result = {}
for k, name in enumerate(("baseline", "neural")):
    ids = np.flatnonzero(rows[:, 0] == k)
    films = [np.load(source / f"{mode}{i}.npy") for i in ids]
    frames = np.stack([rgb(f) for f in films])
    full = rgb(sum(films))
    assert full.shape == (1080, 1920, 3) and np.isfinite(full).all()
    duration = rows[ids, 2].sum()
    budget = 52.0 if run.get("deadline") else duration
    spp = rows[ids, 1]
    v = (
        np.sum(
            spp[:, None, None, None]
            * (frames - np.average(frames, axis=0, weights=spp)) ** 2,
            axis=0,
        )
        / (len(ids) - 1)
        / spp.sum()
    )
    # scale std of the combined estimate to a 52-second budget
    noise = np.sqrt(v * budget / 52)
    mi.Bitmap(full).write(str(p / (name + ".exr")))
    save(name, show(full))
    save(name + "-noise", noise * 16000)
    lum = frames @ Y
    avg = lum.mean((1, 2), dtype=float)
    # First-order luminance precision and independent per-frame dispersion.
    sigmaY = np.sqrt(
        np.sum(
            spp[:, None, None] * (lum - np.average(lum, axis=0, weights=spp)) ** 2,
            axis=0,
        )
        / (len(ids) - 1)
        / spp.sum()
        * budget
        / 52
    )
    d = dict(
        seconds=duration,
        budget=budget,
        noiseY=rms(sigmaY),
        p95=float(np.percentile(sigmaY, 95)),
        spp=spp.sum(),
        noise=rms(noise),
        meanY=float((full @ Y).mean(dtype=float)),
        seY=np.sqrt(
            np.sum(spp * (avg - np.average(avg, weights=spp)) ** 2) / 3 / spp.sum()
        ),
        refY=float((ref @ Y).mean(dtype=float)),
        linearRMSE=rms(full - ref),
        displayRMSE=rms(show(full) - show(ref)),
    )
    for area, (x, y, w, h) in dict(
        wall=(80, 240, 520, 215),
        table=(460, 800, 420, 155),
        bar=(800, 545, 650, 165),
        shelf=(1200, 220, 600, 235),
    ).items():
        d[area] = rms(noise[y : y + h, x : x + w])
    d["means"] = avg.tolist()
    d["maxSigmaY"] = float(sigmaY.max())
    d["p99SigmaY"] = float(np.percentile(sigmaY, 99))
    d["displayPerPass"] = [rms(show(im) - show(ref)) for im in frames]
    if mode != "raw":
        d["budget"] = duration if mode == "spp" else 4 * run["deadline"]
    result[name] = d
    print(name, d)
(p / "metrics.json").write_text(json.dumps(result, indent=2))
(p / "index.html").write_text(
    """<!doctype html><html lang="ja"><meta charset="utf-8">
<title>93 店舗の光源選択</title>
<style>body{background:#111;color:#eee;font:16px system-ui;margin:1rem auto;text-align:center}
#box{position:relative;max-width:1920px;margin:auto}img{width:100%;display:block}
#top{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input{width:55%}button,a{color:#fff;background:#333;padding:6px;border:1px solid #555}</style>
<p>従来 ← <input aria-label="境界" type="range" value="50" oninput="document.querySelector('#top').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)'"> → 学習済み</p>
<p><button onclick="mode('')">同一露出</button> <button onclick="mode('-noise')">推定ノイズ ×16000</button> <a href="baseline.exr">従来 EXR</a> <a href="neural.exr">学習済み EXR</a></p>
<div id="box"><img id="bottom" src="neural.png"><img id="top" src="baseline.png"></div>
<script>function mode(s){document.querySelector('#top').src='baseline'+s+'.png';document.querySelector('#bottom').src='neural'+s+'.png'}</script></html>""",
    encoding="utf8",
)

if mode != "raw":
    page = p / "index.html"
    page.write_text(
        page.read_text(encoding="utf8")
        .replace("93 店舗", f"94 {mode} 店舗")
        .replace("従来", "固定比率")
        .replace("学習済み", "空間別"),
        encoding="utf8",
    )
