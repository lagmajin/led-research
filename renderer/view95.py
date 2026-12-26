"""Paired paths, identical display transform. Compare light approximations only."""

from view92 import root, show, mi, np, json, Image, encode
from model95 import modes
import sys

version = 98 if "--98" in sys.argv else 97 if "--97" in sys.argv else 96 if "--96" in sys.argv else 95
passes = 3 if version >= 96 else 2
seed = 180001 if version==98 else 170001 if version == 97 else 160001 if version == 96 else 150001

p = root / f"output{version}-compare"
p.mkdir(exist_ok=True)
r = {}
for k in modes:
    d = root / (f"output{version}-" + ("r" if version==98 else "v" if version==97 else "") + k)
    x = np.mean([np.load(d / f"pass-{seed + i}.npy") for i in range(passes)], 0)
    assert x.shape == (1080, 1920, 3) and np.isfinite(x).all()
    if k == "full":
        ref = x

    def save(s, z):
        im = Image.fromarray(encode(z, 1))
        im.save(p / (k + s + ".png"))
        if not s:
            im.resize((800, 450)).save(p / (k + "-small.png"))

    save("", show(x))
    if version==98:
        import cv2
        save("-smooth",cv2.bilateralFilter(show(x),5,.08,1.2))
    save("-detail", x[:190, 709:949] * 5.5)
    save("-error", abs(show(x) - show(ref)) * 100)
    mi.Bitmap(x).write(str(p / (k + ".exr")))
    read = lambda name: json.loads((d / (name + ".json")).read_text())
    v = read(f"bake{version}")
    if version == 96:
        from model96 import reference

        with np.load(d / "field96.npz") as f:
            areas, y, lab = f["areas"], f["y"], f["labels"]
            r0 = reference(f["u"], f["q"])
            v["fluxPercent"] = float((areas @ y / (areas @ r0) - 1) * 100)
            v["fieldRMSE"] = float(np.sqrt(np.average((y - r0) ** 2, weights=areas)))
            grouped = np.bincount(lab, areas * y) / np.bincount(lab, areas)
            v["groupedRMSE"] = float(
                np.sqrt(np.average((grouped[lab] - r0) ** 2, weights=areas))
            )
    v.update(read("memory95"))
    v["times"] = read("profile")["render_s"]
    v["linear"] = float(np.sqrt(np.mean((x - ref) ** 2, dtype=float)))
    v["display"] = float(np.sqrt(np.mean((show(x) - show(ref)) ** 2, dtype=float)))
    v["room_rel"] = float(np.mean(x, dtype=float) / np.mean(ref, dtype=float) - 1)
    print(k, v)
    r[k] = v
(p / "scene.json").write_text(json.dumps(r, indent=2))
(p / "index.html").write_text(
    """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>95　乳白球の内部発光板</title>
<style>body{background:#17191b;color:#eee;margin:1rem auto;text-align:center;font:15px system-ui}
button,select,a{display:inline-block;background:#30343a;color:white;border:1px solid #555;padding:.6em;border-radius:.4em;margin:3px}
button[aria-pressed=true]{background:#ffe1ac;color:#322307}
img{display:block;margin:1em auto;max-width:100%;max-height:80vh}p{color:#bbb}</style>
<button data-m="full">1　フル計算</button><button data-m="lut">2　LUT</button>
<button data-m="neural">3　ニューラル</button><button data-m="corrected">4　ニューラル＋差分補正</button>
<select id="view" aria-label="表示"><option value="">店内全景</option><option value="-detail">低露出で拡大</option><option value="-error">フル計算との絶対差 ×100</option></select>
<a id="exr">線形 EXR</a><img id="image" alt="乳白球の比較"><p>左右キーで方式を切替。スペースでフル計算と選択方式を往復。全景は1920×1080、32 spp、ノイズ除去なし。</p>
<script>
const buttons=[...document.querySelectorAll('button')],v=document.querySelector('select'),img=document.querySelector('img')
let id=0,other=2
function set(i){id=i;if(i)other=i;let m=buttons[i].dataset.m;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));img.src=m+v.value+'.png';img.style.width=v.value==='-detail'?'720px':'auto';document.querySelector('a').href=m+'.exr'}
buttons.forEach((b,i)=>b.onclick=()=>set(i));v.onchange=()=>set(id)
onkeydown=e=>{if(e.target===v)return;if(e.key===' '){e.preventDefault();set(id?0:other)}else if(e.key==='ArrowRight')set((id+1)%4);else if(e.key==='ArrowLeft')set((id+3)%4);else if(/^[1234]$/.test(e.key))set(+e.key-1)}
set(0)
</script></html>""",
    encoding="utf8",
)

if version >= 96:
    page = p / "index.html"
    q = r["full"]["config"]
    assert all(v["config"] == q for v in r.values())
    if version==98:
        info="楕円板 3枚　17 × 39 mm　乳白層 2.6 mm　3D散乱　380–780 nm（21帯域）"
    else:info = f" {'楕円' if q[0] else '矩形'}板 {q[1]:g}枚　{q[2]:g} × {q[3]:g} mm　乳白層 {q[7]:g} mm　S = {q[8]:g} /mm　K = {q[9]:g} /mm"

    page.write_text(
        page.read_text(encoding="utf8")
        .replace("95　", f"{version}　")
        .replace("32 spp", "48 spp")
        .replace('<button data-m="full">', f'<p>{info}</p><button data-m="full">'),
        encoding="utf8",
    )

if version==98:
    page.write_text(page.read_text(encoding="utf8").replace("店内全景</option>",'店内全景（未処理）</option><option value="-smooth">全景（表示用ノイズ低減）</option>').replace("ノイズ除去なし。","数値比較とEXRは未処理。"),encoding="utf8")
