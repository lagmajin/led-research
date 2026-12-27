from pathlib import Path
import json, sys
import numpy as np
from PIL import Image

out = Path(__file__).parent / "output145"
sys.path.insert(0, str(out.parents[1] / "experiments/radiometry/145-disk"))
from check import predictions

a = np.loadtxt(out / "audit.csv", delimiter=",")
v = predictions(a)
data = {}
sheet = Image.new("RGB", (1200, 676))
for day, h in [(11, 160), (17, 158), (17, 160), (13, 160), (9, 160), (3, 160)]:
    k = f"{day}_{h}"
    rows = (a[:, 0] == day) & (a[:, 1] == h / 10)
    assert rows.sum() == 3
    data[k] = np.c_[a[rows, 3], v[rows], 100 * a[rows, 31]].round(1).tolist()
    for mode in ["point", "disk", "avg", "lag"]:
        im = Image.open(out / f"{mode}_{k}.png")
        assert im.size == (1920, 1080)
        if day == 11:
            col, row = {"point": (0, 0), "disk": (1, 0), "avg": (0, 1), "lag": (1, 1)}[mode]
            sheet.paste(im.resize((600, 338), Image.Resampling.LANCZOS), (col * 600, row * 338))
sheet.save(out / "comparison.jpg", quality=95)
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>145 太陽円盤と午後の西窓</title>
<style>body{background:#13191e;color:#eee;font:16px system-ui;margin:2vw}input,select{accent-color:#fb8;font:inherit}main{position:relative;margin-top:12px}img,input{display:block;width:100%}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}table{font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.3em;white-space:nowrap}section{overflow:auto}</style>
<h2>午後の西窓　太陽円盤の遮蔽と雲の変化</h2>
<select id=when aria-label=日時></select> 左は点状太陽 ／ 右 <select id=mode aria-label=比較方式><option value=avg>円盤・3分平均</option><option value=disk>円盤・同時刻</option><option value=lag>円盤・気象のみ1分後</option></select>
<main><img id=left alt=従来><img id=right alt=比較></main><input id=slider type=range aria-label=境界>
<p>鉛直照度（lx）と幾何学的な太陽可視率。積算時間・時刻差は仮定。6分は測光のみ。</p>
<section><table><thead><tr><th>席<th>実測<th>点<th>円盤<th>3分<th>6分<th>気象＋1分<th>可視率 %</thead><tbody id=stats></tbody></table></section>
<script>const [when,mode,left,right,slider,stats]=["when","mode","left","right","slider","stats"].map(id=>document.getElementById(id));const rows="""
    + json.dumps(data)
    + """;
for(const c of Object.keys(rows)){let [d,h]=c.split('_');when.add(new Option('3月'+d+'日 '+(h==='158'?'15:48':'16:00')+' CET',c))}
function draw(){
 const k=when.value;left.src='point_'+k+'.png';right.src=mode.value+'_'+k+'.png'
 stats.innerHTML=rows[k].map((a,i)=>'<tr><td>'+(i+1)+a.map(x=>'<td>'+x).join('')).join('')
}
when.onchange=mode.onchange=draw;slider.oninput=()=>right.style.clipPath='inset(0 0 0 '+slider.value+'%)';draw()
</script></html>""",
    encoding="utf8",
)
