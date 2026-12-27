from pathlib import Path
import json, sys
from PIL import Image
import numpy as np

out = Path(__file__).parent / "output146"
sys.path.insert(0, str(out.parents[1] / "experiments/radiometry/146-limb"))
from check import a, predict

base = predict()
timed = predict(0.75)
data = {}
sheet = Image.new("RGB", (1200, 676))
for day, h in [(11, 160), (17, 158), (9, 160), (13, 159)]:
    k = f"{day}_{h}"
    mask = (a[:, 0] == day) & (a[:, 1] == h / 10)
    data[k] = np.c_[a[mask, 3], base[mask][:, [0, 1, 3, 5, 6, 8, 9]], timed[mask, 3]].round().tolist()
    for mode in ["disk", "limb", "thin", "wide", "sync"]:
        im = Image.open((out if mode != "disk" else out.parent / "output145") / f"{mode}_{k}.png")
        assert im.size == (1920, 1080)
        if day == 11 and mode in ["disk", "sync"] or day == 17 and mode in ["thin", "wide"]:
            sheet.paste(
                im.resize((600, 338), Image.Resampling.LANCZOS),
                (600 * int(mode in ["sync", "wide"]), 338 * int(day == 17)),
            )
sheet.save(out / "comparison.jpg", quality=95)
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width"><title>146 午後の窓と測光器</title>
<style>body{background:#13191e;color:#eee;font:16px system-ui;margin:2vw}input,select{accent-color:#fb8;font:inherit}main{position:relative;margin-top:12px}img,input{display:block;width:100%}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}table{font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.3em;white-space:nowrap}section{overflow:auto}</style>
<h2>午後の西窓　周縁減光と遮光部材</h2>
<select id=when aria-label=日時></select> 左は一様円盤 ／ 右 <select id=mode aria-label=比較方式><option value=sync>周縁減光と気象補間</option><option value=limb>周縁減光のみ</option><option value=thin>周縁減光と遮光幅 −5 mm</option><option value=wide>周縁減光と遮光幅 ＋5 mm</option></select>
<main><img id=left alt=一様><img id=right alt=比較></main><input id=slider type=range aria-label=境界>
<p>鉛直照度（lx）。位置・幅・気象の各列は周縁減光と半径8 mmを仮定。カメラは固定。</p>
<section><table><thead><tr><th>席<th>実測<th>一様点受光<th>減光点受光<th>半径8 mm<th>位置−1 cm<th>位置＋1 cm<th>幅−5 mm<th>幅＋5 mm<th>気象補間</thead><tbody id=stats></tbody></table></section>
<script>const [when,mode,left,right,slider,stats]=["when","mode","left","right","slider","stats"].map(id=>document.getElementById(id));const rows="""
    + json.dumps(data)
    + """;
for(const c of Object.keys(rows)){let [d,h]=c.split('_');when.add(new Option('3月'+d+'日 '+(h==='158'?'15:48':h==='159'?'15:54':'16:00')+' CET',c))}
function draw(){
 const k=when.value;left.src='../output145/disk_'+k+'.png';right.src=mode.value+'_'+k+'.png'
 stats.innerHTML=rows[k].map((a,i)=>'<tr><td>'+(i+1)+a.map(x=>'<td>'+x).join('')).join('')
}
when.onchange=mode.onchange=draw;slider.oninput=()=>right.style.clipPath='inset(0 0 0 '+slider.value+'%)';draw()
</script></html>""",
    encoding="utf8",
)
