from pathlib import Path
import json, sys
from PIL import Image

out = Path(__file__).parent / "output147"
sys.path.insert(0, str(out.parents[1] / "experiments/radiometry/147-photo"))
from check import predictions

a = predictions()
data = {}
for day, h in [(17, 158), (9, 160), (13, 159), (11, 160)]:
    key = f"{day}_{h}"
    for tag in ["real", "match", "base", "edge", "photo"]:
        assert Image.open(out / f"{tag}_{key}.png").size == (1920, 1080)
    data[key] = a[(a[:, 0] == day) & (a[:, 1] == h / 10), 3:].round().tolist()
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width"><title>147 西窓の実写照合</title>
<style>body{background:#15191e;color:#eee;font:16px system-ui;margin:2vw}input,select{accent-color:#fb8;font:inherit}main{position:relative;margin-top:12px}img,input{display:block;width:100%}#right{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}table{font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.3em;white-space:nowrap}section{overflow:auto}a{color:skyblue}</style>
<h2>午後の西窓　実写と影の照合</h2>
<select id=when aria-label=日時></select>　<select id=mode aria-label=比較方式>
<option value=match>実写 ／ 写真推定幅 111 mm</option><option value=base>実写 ／ CAD幅 120 mm</option><option value=both>CAD ／ 写真推定幅</option><option value=edge>影の境界を表示</option><option value=photo>室内全景</option></select>
<main><img id=left alt=基準><img id=right alt=比較></main><input id=slider type=range aria-label=境界>
<p id=hint></p><section><table><thead><tr><th>鉛直照度 lx<th>実測<th>CAD<th>推定幅<th>推定幅＋席1支持部</thead><tbody id=stats></tbody></table></section>
<p>実写は700 px角の魚眼写真を同じ画角に再投影。席1の支持部は受光面位置の候補。照度は半径8 mmの仮定。</p>
<a href="https://doi.org/10.5281/zenodo.5919054">Clotilde Pierson (2022) DL_NL</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
<script>const [when,mode,left,right,slider,stats,hint]=["when","mode","left","right","slider","stats","hint"].map(id=>document.getElementById(id));const rows="""
    + json.dumps(data)
    + """;
for(const c of Object.keys(rows)){let [d,h]=c.split('_');when.add(new Option('3月'+d+'日 '+(h==='158'?'15:48':h==='159'?'15:54':'16:00')+' CET',c))}
function draw(){
 const k=when.value,m=mode.value,single=['edge','photo'].includes(m)
 left.src=(m==='both'?'base':'real')+'_'+k+'.png';right.src=(m==='both'?'match':m)+'_'+k+'.png'
 slider.style.display=single?'none':'block'
 right.style.clipPath='inset(0 0 0 '+(single?0:slider.value)+'%)'
 hint.textContent=m==='edge'?'白 実写 ／ 赤 CAD ／ 水色 写真推定幅':single?'前回と同じ全景カメラ':'スライダーで左右を比較'
 stats.innerHTML=rows[k].map((a,i)=>'<tr><td>席'+(i+1)+a.map(x=>'<td>'+x).join('')).join('')
}
when.onchange=mode.onchange=draw;slider.oninput=draw;draw()
</script></html>""",
    encoding="utf8",
)
