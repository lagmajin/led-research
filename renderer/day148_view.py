from day148_fetch import out, cases
import json, cv2, numpy as np
from PIL import Image
from day147_fetch import path
import sys

sys.path.insert(0, str(out.parents[1] / "experiments/radiometry/148-hdr"))
from check import lux, load

labels = [
    "従来",
    "露出のみ",
    "色変換＋拡散",
    "色変換＋GGX",
    "色変換＋反射率2倍（仮説）",
    "色かぶり抑制",
    "実写HDR→JPEG推定",
    "線形輝度差",
    "影の境界",
]
names = ["original", "exp", "corrected", "coat", "double", "neutral", "replay", "err", "edge"]
sheet = Image.new("RGB", (1260, 708))
stats = load("display").reshape(4, 11, -1)
tiles = load("tiles").reshape(4, 18, 32, -1)
edges = load("edges").reshape(4, 57, -1)
table = {}
for i, (day, h) in enumerate(cases):
    k = f"{day}_{h}"
    im = cv2.imread(str(out / f"ref_{k}.png"))
    for idx, color in [(3, (255, 255, 255)), (4, (0, 90, 255)), (9, (255, 200, 0))]:
        p = edges[i][:, [idx, 2]].astype("int32")
        cv2.polylines(im, [p], False, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(out / f"edge_{k}.png"), im)
    r = np.log2(tiles[i, :, :, 5] / tiles[i, :, :, 3])
    r = np.clip((r - np.median(r)) / 2, -1, 1)
    field = np.stack(
        [255 - 210 * np.maximum(0, r), 255 - 185 * np.abs(r), 255 + 210 * np.minimum(0, r)], axis=2
    )
    cv2.imwrite(
        str(out / f"err_{k}.png"),
        cv2.resize(np.uint8(field), (1920, 1080), interpolation=cv2.INTER_NEAREST),
    )
    table[k] = [
        stats[i, [0, 6, 8, 9, 10, 4, 5], 3].round(2).tolist(),
        lux().reshape(4, 3, 4)[i, :, :3].round().tolist(),
    ]
    for name in ["ref", *names]:
        f = path / f"match_{k}.png" if name == "original" else out / f"{name}_{k}.png"
        pic = Image.open(f)
        assert pic.size == (1920, 1080)
        if i and name in ("ref", "original", "coat"):
            sheet.paste(
                pic.resize((420, 236), Image.Resampling.LANCZOS),
                (420 * ["ref", "original", "coat"].index(name), 236 * (i - 1)),
            )
sheet.save(out / "comparison.jpg", quality=96)
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width"><title>148 実写HDR比較</title>
<style>body{background:#15191e;color:#eee;font:16px system-ui;margin:2vw}input,select{accent-color:#fb8;font:inherit}main{position:relative;margin-top:12px}img,input{display:block;width:100%}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}table{font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.3em;white-space:nowrap}section{overflow:auto}a{color:skyblue}</style>
<h2>午後の西窓　実写HDRと反射の比較</h2>
<select id=when aria-label=日時></select>　左は実写 ／ 右 <select id=mode aria-label=方式></select>
<main><img id=left alt=実写><img id=right alt=比較></main><input id=slider type=range aria-label=境界>
<p id=hint></p><section><table><thead><tr><th>鉛直照度 lx<th>実測<th>拡散<th>GGX</thead><tbody id=stats></tbody></table></section>
<p>実写は魚眼JPEGを再投影。実写HDRは未校正。表示設定で照度は変化しません。</p>
<a href="https://doi.org/10.5281/zenodo.5919054">Clotilde Pierson (2022) DL_NL</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
<script>const [when,mode,left,right,slider,stats,hint]=["when","mode","left","right","slider","stats","hint"].map(id=>document.getElementById(id));const [rows,labels,names]="""
    + json.dumps([table, labels, names])
    + """;
for(const c of Object.keys(rows)){let [d,h]=c.split('_');when.add(new Option('3月'+d+'日 '+(h==='158'?'15:48':h==='159'?'15:54':'16:00')+(d==='9'?' 校正':' 検証'),c))}
labels.forEach((l,i)=>mode.add(new Option(l,names[i])))
when.selectedIndex=1;mode.selectedIndex=3;
function draw(){
 const k=when.value,m=mode.value,single=m==='edge'||m==='err'
 left.src='ref_'+k+'.png';right.src=(m==='original'?'../output147/match':m)+'_'+k+'.png'
 slider.style.display=single?'none':'block'
 right.style.clipPath='inset(0 0 0 '+(single?0:slider.value)+'%)'
 hint.textContent=m==='edge'?'白 実写 ／ 赤 従来 ／ 水色 GGX＋色変換':m==='err'?'相対的に計算が明るい領域は赤、暗い領域は青。白は対数差の中央値、両端は±2段。':'RGB平均絶対誤差 '+rows[k][0][mode.selectedIndex]+' ／ 255'
 stats.innerHTML=rows[k][1].map((a,i)=>'<tr><td>席'+(i+1)+a.map(x=>'<td>'+x).join('')).join('')
}
when.onchange=mode.onchange=draw;slider.oninput=()=>right.style.clipPath='inset(0 0 0 '+slider.value+'%)';draw()
</script></html>""",
    encoding="utf8",
)
