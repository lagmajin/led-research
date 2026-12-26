"""Generate EXRs, an offline comparison, and cross-product records for check.py."""

from view92 import root, np, json, Image, encode, show, mi, cv2
from design98 import adapt
import sys

src = root / ("output100-" + (sys.argv[1] if len(sys.argv) > 1 else "final"))
out = src / "compare"
out.mkdir(exist_ok=True)
data = dict(times=json.loads((src / "timing.json").read_text()))
assert len(data["times"]) == 18
control = root / "output100-control"
extra = json.loads((control / "timing.json").read_text())
assert len(extra) == 6
data["times"].extend([["control", *row[1:]] for row in extra])
hitmap = np.load(src / "fold" / "hits.npy")
inside = np.zeros_like(hitmap, dtype=bool)
inside[184:528, 1000:1916] = True
areas = {
    "wall": np.s_[185:580, 345:654],
    "shelf": np.s_[306:490, 1060:1720],
    "glints": inside & (hitmap > 0),
    "room": ~inside,
    "all": np.s_[:, :],
}
print("glints within crop", areas["glints"].sum())
for name in ["old", "fold", "focus", "control"]:
    folder = control / "focus" if name == "control" else src / name
    rec = data[name] = {"regions": {}}
    if name in ("old", "fold"):
        rec["probe"] = json.loads((folder / "glints.json").read_text())
        mask = np.load(folder / "hits.npy")
        Image.fromarray(np.round(mask * 255 / 16).astype("uint8")).crop(
            (996, 180, 1920, 532)
        ).save(out / (name + "-hits.png"))
    x = np.stack([np.load(folder / f"{i}.npy") for i in range(6)])
    y = x @ np.array([0.2126, 0.7152, 0.0722], dtype="f")
    for key, region in areas.items():
        v = np.stack([im[region].ravel() for im in y]).astype(float)
        rec["regions"][key] = dict(
            count=v.shape[1],
            mean=v.mean(1).tolist(),
            gram=(v @ v.T / v.shape[1]).tolist(),
        )
    # Fixed, geometry-derived mask and the same two horizontal neighbours in all images.
    row, col = np.nonzero(inside & (hitmap > 8))
    rec["profiles"] = (
        np.stack([y[:, row, col + dx] for dx in range(-3, 4)], axis=2)
        .mean(axis=1, dtype=float)
        .tolist()
    )
    avg = x.mean(0)
    mi.Bitmap(avg).write(str(out / (name + ".exr")))
    wb = show(adapt(avg))
    img = Image.fromarray(encode(wb, 1))
    img.save(out / (name + ".png"))
    img.crop((996, 180, 1920, 532)).save(out / (name + "-shelf.png"))
    img.crop((345, 185, 654, 580)).save(out / (name + "-wall.png"))
    img.crop((1060, 306, 1720, 490)).save(out / (name + "-detail.png"))
    img.resize((800, 450)).save(out / (name + "-small.png"))
    noise = np.mean([np.mean((show(adapt(z)) - wb) ** 2, axis=2) for z in x], axis=0)
    weight = np.clip(cv2.blur(noise, (5, 5)) * 35, 0, 1)[:, :, None]
    smooth = wb * (1 - weight) + cv2.bilateralFilter(wb, 7, 0.22, 1.7) * weight
    Image.fromarray(encode(smooth, 1)).save(out / (name + "-smooth.png"))
    sigma = np.sqrt(y.var(axis=0, ddof=1) / 6)
    Image.fromarray(np.rint(np.clip(sigma / 0.00008, 0, 1) * 255).astype("uint8")).save(
        out / (name + "-noise.png")
    )
(out / "measurements.json").write_text(json.dumps(data, indent=2))
(out / "index.html").write_text(
    """<!doctype html><meta charset=utf-8><title>100 棚照明と反射</title>
<style>body{background:#17191b;color:#eee;font:16px system-ui;text-align:center}button,select,a{background:#333;color:white;font:inherit;padding:8px;border:0;margin:4px}button.active{background:#176251}img{display:block;margin:1em auto;max-width:98%;max-height:82vh}#photo.zoom{max-height:none;max-width:none}</style>
<button>1 従来</button><button>2 斜め配置</button><button>3 棚重点・層化</button><button>4 棚重点・独立（別計測）</button>
<select id=mode><option value="">全景</option><option value="-smooth">全景・表示用平滑化</option><option value="-wall">左壁</option><option value="-shelf">ボトル棚</option><option value="-detail">中段・等倍</option><option value="-hits">棚・反射光路の占有率</option><option value="-noise">推定ノイズ（白 Y σ=0.00008）</option></select>
<a id=exr>EXR</a><img id=photo alt="店舗比較"><p>各54秒枠、未処理の全景と拡大、平滑化は表示専用。数字キーで切替。画像クリックで等倍。占有率は白で16本中16本。2〜4の形状は共通。</p>
<script>let index=1;const buttons=document.querySelectorAll('button');function set(i){index=i;let name=['old','fold','focus','control'][i];exr.href=name+'.exr';if(mode.value==='-hits'&&i>=2)name='fold';photo.src=name+mode.value+'.png';buttons.forEach((b,j)=>b.classList.toggle('active',i===j))}buttons.forEach((b,j)=>b.onclick=()=>set(j));mode.onchange=()=>set(index);photo.onclick=()=>photo.classList.toggle('zoom');onkeydown=e=>{if(/^[1234]$/.test(e.key))set(+e.key-1)};set(1)</script>""",
    encoding="utf8",
)
