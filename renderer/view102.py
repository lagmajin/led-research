"""Paired differences and local offline FHD viewer."""

from view92 import root, mi, Image, encode, np, json
from interior101 import lum

p = root / "output102"
m = json.loads((p / "controls.json").read_text())
names = ["photo", "rgb", "empty", "base", "bare", "clear", "deep"]
a = {k: np.array(mi.Bitmap(str(p / (k + ".exr")))) for k in names}
mask = {k: np.load(p / (k + ".npy")) for k in ["top", "glass"]}
mask["all"] = np.ones_like(mask["top"])


def noise(k):
    return np.load(p / (k + "-half.npy")) - a[k] if k != "photo" else 0


m["footprint"] = json.loads((p / "footprint.json").read_text())
# Two different wood surfaces in the same part of the frame. No identity assumed.
m["patch"] = {}
for k in ("photo", "base", "bare"):
    y = lum(a[k])[908:945, 840:1330]
    keep = mask["top"][908:945, 840:1330]
    m["patch"][k] = np.percentile(y[keep], [5, 50, 95]).tolist()
m["stats"] = {}
for region, keep in mask.items():
    rows = {}
    baseline = "photo" if region == "all" else "base"
    for k in (
        ["photo", "rgb", "empty"]
        if region == "all"
        else ["base", "bare", "clear", "deep"]
    ):
        x = a[k][keep]
        y = lum(x)
        delta = y - lum(a[baseline][keep])
        residual = (
            lum((noise(k) - noise(baseline))[keep])
            if baseline != k
            else np.zeros_like(y)
        )
        rows[k] = dict(
            rgb=x.mean(0, dtype=float).tolist(),
            count=int(len(y)),
            mean=float(y.mean(dtype=float)),
            p95=float(np.percentile(y, 95)),
            mse=float((delta**2).mean(dtype=float)),
            residual=float((residual**2).mean(dtype=float)),
        )
    m["stats"][region] = rows
a["matched"] = np.array(mi.Bitmap(str(p / "matched.exr")))
for k in [*names, "matched"]:
    im = Image.open(p / (k + ".png"))
    im.crop((625, 439, 1290, 971)).save(p / (k + "-detail.png"))
    v = "matched" if k in names[:3] or k == "matched" else "base"
    delta = np.abs(
        np.array(im, dtype=float) - np.array(Image.open(p / (v + ".png")), dtype=float)
    )
    Image.fromarray(np.clip(8 * delta, 0, 255).astype("uint8")).save(
        p / (k + "-diff.png")
    )
m["upperRows"] = np.round(m["upperRows"], 10).tolist()
(p / "measurements.json").write_text(json.dumps(m))
(p / "index.html").write_text(
    """<!doctype html><meta charset=utf-8><title>102 Warm Bar</title><style>body{background:#18191c;color:white;text-align:center;font:15px system-ui}button,a,select{padding:.6em;color:white;background:#36373c;border:none;font:inherit;margin:3px}button.on{background:#126359}img{display:block;max-width:100%;max-height:78vh;margin:1em auto}img.zoom{max-height:none;max-width:none}</style>
<button>1 実写HDR投影</button><button>2 RGB背景</button><button>3 分光背景</button><button>4 店舗材質</button><button>5 卓上コートなし</button><button>6 液体吸収なし</button><button>7 深度48</button><button>8 実写・画素平均</button>
<select id=mode><option value="">全景</option><option value="-detail">ボトル・天板</option><option value="-diff">表示差の絶対値×8</option></select><a id=exr>EXR</a>
<img id=photo alt="Warm Bar"><p>数字で切替、画像クリックで等倍。差分基準は1〜3が8の画素平均、4〜7が店舗材質。露出固定、平滑化なし。</p>
<script>let i=3;const b=document.querySelectorAll('button');function draw(){let n=['photo','rgb','empty','base','bare','clear','deep','matched'][i];photo.src=n+mode.value+'.png';exr.href=n+'.exr';b.forEach((v,k)=>v.classList.toggle('on',k===i))}b.forEach((v,k)=>v.onclick=()=>{i=k;draw()});mode.onchange=draw;photo.onclick=()=>photo.classList.toggle('zoom');onkeydown=e=>{if(/^[1-8]$/.test(e.key)){i=+e.key-1;draw()}};draw()</script>""",
    encoding="utf8",
)
