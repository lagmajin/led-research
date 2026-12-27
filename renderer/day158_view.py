"""Full HD linear differences. Denoising and tone curve only after separation."""

from day158 import scene, mi, d, np, dest, m
from day147_camera import camera
from day146 import limb
from PIL import Image

b, z, down, _ = camera()
day, h = 17, 16
dirs = m.disk(m.position(day, h), 12)
beam = m.source(day, h)[1]
for mask in range(8):
    sc, u = scene(mask, False)
    par = mi.traverse(sc.sensors()[0])
    par["to_world"] = mi.Transform4f(
        d.T.look_at(
            origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist()
        )
    )
    par["x_fov"] = 110.0
    par.update()
    u(h, day)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    total = 0
    for j, (v, L) in enumerate(zip(dirs, limb(12))):
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
        sun["to_world"] = d.T.look_at(
            origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1]
        )
        sun.update()
        total += np.asarray(mi.render(sc, seed=15800 + j, spp=8))
    np.save(dest / f"mask{mask}.npy", total / 12)
    if mask == 7:
        sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
        sun.update()
        sky = (
            sum(np.asarray(mi.render(sc, seed=15800 + j, spp=8)) for j in range(12))
            / 12
        )
        np.save(dest / "sky.npy", sky)
    print(mask, flush=True)
    del sc, u, sun, par
parts = np.array([np.load(dest / f"mask{i}.npy") for i in range(8)])
full = parts[7].copy()
for flag in [1, 2, 4]:
    for i in range(8):
        if i & flag:
            parts[i] -= parts[i ^ flag]
assert np.allclose(parts.sum(0), full, atol=1e-6)
denoise = mi.OptixDenoiser(input_size=[1920, 1080])


def display(name, xyz, scale):
    rgb = np.array(denoise(mi.TensorXf(np.maximum(0, xyz)))) @ np.array(
        [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]]
    )
    x = np.maximum(scale * rgb, 0)
    x = x / (1 + x)
    img = Image.fromarray(
        np.uint8(
            np.clip(
                np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
                * 255,
                0,
                255,
            )
        )
    )
    img.save(dest / f"{name}.png")
    return img


board = Image.new("RGB", (1440, 810))
for i, (name, xyz, scale) in enumerate(
    [
        ("full", full, 12),
        ("sky", sky, 12),
        ("sun", full - sky, 12),
        ("base", parts[0], 12),
        ("outdoor", full - parts[0], 100),
        ("ground", parts[1], 100),
        ("buildings", parts[2], 100),
        ("trees", parts[4], 100),
        ("mixed", parts[[3, 5, 6, 7]].sum(0), 100),
    ]
):
    board.paste(
        display(name, xyz, scale).resize((480, 270), Image.Resampling.LANCZOS),
        ((i % 3) * 480, (i // 3) * 270),
    )
board.save(dest / "preview.jpg", quality=94)
labels = [
    "全景",
    "天空由来",
    "太陽由来",
    "屋外3群を除外",
    "屋外3群の合計",
    "地面のみ",
    "周辺建物のみ",
    "樹木のみ",
    "複数群",
]
names = [
    "full",
    "sky",
    "sun",
    "base",
    "outdoor",
    "ground",
    "buildings",
    "trees",
    "mixed",
]
for name in names:
    with Image.open(dest / (name + ".png")) as img:
        assert img.size == (1920, 1080)
options = "".join(
    f'<option value="{name}">{label}</option>' for name, label in zip(names, labels)
)
(dest / "index.html").write_text(
    """<!doctype html><html lang="ja"><meta charset="utf-8"><title>158 窓際の光路</title>
<style>body{background:#14191f;color:#eef;margin:1em;font:18px sans-serif}select,button{font:inherit;padding:.35em}img{max-width:100%;margin-top:1em}p{color:#bdcbd5}</style>
実験158　3月17日 16時　<select id="pass">"""
    + options
    + """</select> <button id="reset">全景</button>
<span id="gain"></span><br><img id="shot" alt="光路別のフルHD画像">
<p>上から4項目は共通露出。残りは弱い成分を見るため表示倍率を上げています。各画像は分離後にノイズ低減と階調変換を行いました。</p>
<script>
const s=document.getElementById('pass');
s.onchange=()=>{document.getElementById('shot').src=s.value+'.png';document.getElementById('gain').textContent=s.selectedIndex<4?'共通露出':'表示 ×8.33'};
document.getElementById('reset').onclick=()=>{s.selectedIndex=0;s.onchange()};s.onchange();
</script></html>""",
    encoding="utf-8",
)
