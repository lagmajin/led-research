"""Project CC0 indoor panoramas for a display-only comparison with experiment 100."""

from view92 import root, mi, Image, np, json, encode, show, cv2
from design98 import adapt
import hashlib
from urllib.request import urlretrieve

out = root / "output101"
out.mkdir(exist_ok=True)
scenes = {
    "warm_bar": 69,
    "comfy_cafe": -52,
    "warm_restaurant_night": -115,
    "fold": None,
}


def lum(a):
    return a @ np.array([0.2126, 0.7152, 0.0722], dtype="f")


def project(a, yaw):
    # Zero pitch, 74 degree horizontal FOV. Equirectangular texel centers.
    f = 960 / np.tan(np.deg2rad(37))
    x, y = np.meshgrid(
        (np.arange(1920) + 0.5 - 960) / f, (np.arange(1080) + 0.5 - 540) / f
    )
    u = (0.5 + (np.arctan(x) + np.deg2rad(yaw)) / (2 * np.pi)) * a.shape[1] - 0.5
    v = (0.5 + np.arctan2(y, np.sqrt(1 + x * x)) / np.pi) * a.shape[0] - 0.5
    return cv2.remap(
        a, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )


def shoulder(x, mid):
    # Preserve Y through gamut compression by mixing toward neutral.
    y = lum(x)[..., None]
    k = (1 - mid) / mid
    rgb = x / (k + y)
    l = y / (k + y)
    return l + (rgb - l) * np.minimum(
        1, (1 - l) / np.maximum(rgb.max(2, keepdims=True) - l, 1e-8)
    )


if __name__ == "__main__":
    stats = {}
    for name, yaw in scenes.items():
        p = (
            out / (name + ".exr")
            if yaw is not None
            else root / "output100-final/compare/fold.exr"
        )
        if not p.exists() and yaw is not None:
            urlretrieve(
                f"https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/4k/{name}_4k.exr", p
            )
        a = np.array(
            mi.Bitmap(str(p)).convert(
                mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False
            )
        )
        x = np.maximum(project(a, yaw) if yaw is not None else adapt(a), 0)
        assert np.isfinite(x).all()
        x = x / np.median(lum(x))
        current = show(x * 0.00016)
        mid = float(np.median(lum(current)))
        alt = shoulder(x, mid)
        assert np.allclose(lum(alt), lum(x) / (lum(x) + (1 - mid) / mid), atol=2e-6)
        row = dict(hash=hashlib.sha256(p.read_bytes()).hexdigest(), yaw=yaw)
        for mode, z in [("linear", x), ("current", current), ("alt", alt)]:
            row[mode] = np.percentile(lum(z), [5, 50, 95, 99.9]).tolist()
            if mode != "linear":
                im = Image.fromarray(encode(z, 1))
                im.save(out / f"{name}-{mode}.png")
                im.resize((580, 326)).save(out / f"{name}-{mode}-sm.png")
        stats[name] = row
    (out / "measurements.json").write_text(json.dumps(stats, indent=2))
    (out / "index.html").write_text(
        """<!doctype html><meta charset=utf-8><title>101 実写とCG</title>
    <style>body{text-align:center;background:#161719;color:white;font:16px system-ui}button,a{color:white;background:#34373a;border:0;padding:.7em;margin:4px;font:inherit}button.on{background:#166658}img{display:block;margin:1em auto;max-height:76vh;max-width:100%}</style>
    <div><button>Warm Bar</button><button>Comfy Café</button><button>Warm Restaurant Night</button><button>CG 店舗</button></div>
    <button>現行</button><button>輝度基準</button><a id=source>配布元</a>
    <img id=photo alt="室内の比較"><p>画像クリックで表示変換切替。横画角74°、露出は画面の中央値で正規化。実写はCC0のHDRIから投影。異なる室内の比較。</p>
    <script>let i=0,j=0;const b=document.querySelectorAll('button');function draw(){let n=['warm_bar','comfy_cafe','warm_restaurant_night','fold'][i];photo.src=n+(j?'-alt.png':'-current.png');source.href=i===3?'../output100-final/compare/index.html':'https://polyhaven.com/a/'+n;b.forEach((v,k)=>v.classList.toggle('on',k===i||k===4+j))}b.forEach((v,k)=>v.onclick=()=>{if(k<4)i=k;else j=k-4;draw()});photo.onclick=()=>{j=1-j;draw()};draw()</script>""",
        encoding="utf8",
    )
