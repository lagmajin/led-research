from PIL import Image
from pathlib import Path
import numpy as np, json

out = Path(__file__).parent / "output144"
cases = ["9_16", "11_16", "9_15", "9_14", "4_15", "7_15"]
labels = ["従来", "光量校正", "天空由来", "太陽由来", "周辺建物の反射（差分表示）", "建物を黒くした対照"]
names = ["base", "fit", "sky", "solar", "facade", "black"]
sheet = Image.new("RGB", (1200, 676))
for i, k in enumerate(names[:4]):
    im = Image.open(out / f"{k}_9_16.png")
    sheet.paste(im.resize((600, 338), Image.Resampling.LANCZOS), (600 * (i % 2), 338 * (i // 2)))
sheet.save(out / "comparison.jpg", quality=94)
rows = {}
for group in ["train", "test", "holdout"]:
    a, d = [np.loadtxt(out / (group + s + ".csv"), delimiter=",") for s in ["", "_direct"]]
    for r, x in zip(a, d):
        key = f"{int(r[0])}_{int(r[1])}"
        rows.setdefault(key, []).append(
            [round(float(y)) for y in [r[3], r[8], x[6], r[8] + x[6], r[8] - r[14]]]
        )
for c in cases:
    for k in names if c == "9_16" else names[:2]:
        assert Image.open(out / f"{k}_{c}.png").size == (1920, 1080)
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width"><title>144 午後の西窓</title>
<style>body{background:#16191d;color:#eee;font:16px system-ui;margin:2vw}input,select{accent-color:#fb8;font:inherit}main{position:relative}img,input{display:block;width:100%}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}table{font-variant-numeric:tabular-nums;font-size:clamp(12px,2vw,16px)}td,th{text-align:right;padding:.3em}</style>
<h2>午後の西窓　測光と光路</h2>
<select id=when aria-label=日時></select>　左は従来 ／ 右 <select id=mode aria-label=比較方式></select>
<main><img id=left alt=従来><img id=right alt=比較></main><input id=slider type=range aria-label=境界>
<p>鉛直照度（lx）。直射補正は測光器だけに適用。画像の光量校正とは別の比較です。</p>
<table><thead><tr><th>席<th>実測<th>従来<th>直射追加分<th>追加後<th>建物由来</thead><tbody id=stats></tbody></table>
<p>3月9日16時は光路別に切替可。建物由来は従来値の内数。差分画像のみ負値を除いて表示。</p>
<script>const [when,mode,left,right,slider,stats]=["when","mode","left","right","slider","stats"].map(id=>document.getElementById(id));const [cases,labels,keys,rows]="""
    + json.dumps([cases, labels, names, rows])
    + """;
for(const c of cases)when.add(new Option('3月'+c.replace('_','日 ')+'時',c))
function draw(){right.src=mode.value+'_'+when.value+'.png'}
function update(){
 const k=when.value;left.src='base_'+k+'.png';mode.replaceChildren()
 for(let i=1;i<(k==='9_16'?6:2);i++)mode.add(new Option(labels[i],keys[i]))
 stats.innerHTML=rows[k].map((a,i)=>'<tr><td>'+(i+1)+a.map(x=>'<td>'+x).join('')).join('')
 draw()
}
when.onchange=update;mode.onchange=draw;slider.oninput=()=>right.style.clipPath='inset(0 0 0 '+slider.value+'%)';update()
</script></html>""",
    encoding="utf8",
)
