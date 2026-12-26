"""Measure raw Y dispersion and build display-only views."""

from view92 import root, np, json, Image, encode, show, mi, cv2
from design98 import adapt

out = root / "output99-compare"
out.mkdir(exist_ok=True)
data = {}
areas = {
    "wall": np.s_[185:580, 345:654],
    "shelf": np.s_[306:490, 1060:1720],
    "table": np.s_[828:954, 575:1032],
    "all": np.s_[:, :],
}
for name, folder in [("old", "98-design"), ("guide", "99-guide"), ("wide", "99-soft")]:
    p = root / ("output" + folder)
    if not (p / "profile.json").exists():
        continue
    x = np.stack([np.load(p / f"pass-{i}.npy") for i in range(180001, 180013)])
    y = x @ np.array([0.2126, 0.7152, 0.0722], dtype="f")
    stats = dict(seconds=json.loads((p / "profile.json").read_text())["render_s"])
    for label, roi in areas.items():
        a = y[(slice(None), *roi)]
        stats[label] = [
            a.mean((1, 2), dtype=float).tolist(),
            float(a.var(0, ddof=1, dtype=float).mean()),
        ]
    print(
        name,
        {
            k: (np.mean(v[0]), np.sqrt(v[1] / 12))
            for k, v in stats.items()
            if k != "seconds"
        },
    )
    data[name] = stats
    avg = x.mean(0)
    mi.Bitmap(avg).write(str(out / (name + ".exr")))
    wb = show(adapt(avg))
    img = Image.fromarray(encode(wb, 1))
    img.save(out / (name + ".png"))
    img.crop((1060, 306, 1720, 490)).save(out / (name + "-shelf.png"))
    img.crop((345, 185, 654, 580)).save(out / (name + "-wall.png"))
    img.resize((800, 450)).save(out / (name + "-small.png"))
    noise = np.mean([np.mean((show(adapt(z)) - wb) ** 2, axis=2) for z in x], axis=0)
    weight = np.clip(cv2.blur(noise, (5, 5)) * 35, 0, 1)[:, :, None]
    smooth = wb * (1 - weight) + cv2.bilateralFilter(wb, 7, 0.22, 1.7) * weight
    Image.fromarray(encode(smooth, 1)).save(out / (name + "-smooth.png"))
    del x, y, a
for k in ["base", "wide"]:
    p = root / ("output99-" + k)
    data[k + "Probe"] = json.loads((p / "glints.json").read_text())
    hits = np.load(p / "hits.npy")
    Image.fromarray(np.round(hits * 255 / 16).astype("uint8")).crop(
        (1060, 306, 1720, 490)
    ).save(out / (k + "-hits.png"))
(out / "measurements.json").write_text(json.dumps(data, indent=2))
(out / "index.html").write_text(
    """<!doctype html><meta charset=utf-8><title>99 店舗照明</title>
<style>body{background:#17191b;color:#eee;font:16px system-ui;text-align:center}button,select,a{background:#333;color:white;font:inherit;padding:8px;border:0;margin:4px}button.active{background:#176251}img{display:block;margin:1em auto;max-width:98%;max-height:82vh}#photo.zoom{max-height:none;max-width:none}</style>
<button>1 旧抽選</button><button>2 新抽選</button><button>3 新抽選＋幅広</button>
<select id=mode><option value="">全景</option><option value="-smooth">全景・表示用平滑化</option><option value="-wall">左壁</option><option value="-shelf">ボトル棚</option><option value="-hits">棚・反射光路の占有率</option></select>
<a id=exr>EXR</a><img id=photo alt="店舗比較"><p>数字キーで切替。画像クリックで等倍。占有率は白で16本中16本。1と2の形状は共通。</p>
<script>let index=1;const buttons=document.querySelectorAll('button');function set(i){index=i;let name=['old','guide','wide'][i];exr.href=name+'.exr';if(mode.value==='-hits'&&i<2)name='base';photo.src=name+mode.value+'.png';buttons.forEach((b,j)=>b.classList.toggle('active',i===j))}buttons.forEach((b,j)=>b.onclick=()=>set(j));mode.onchange=()=>set(index);photo.onclick=()=>photo.classList.toggle('zoom');onkeydown=e=>{if(/^[123]$/.test(e.key))set(+e.key-1)};set(1)</script>""",
    encoding="utf8",
)
