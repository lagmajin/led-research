from pathlib import Path
from PIL import Image
import numpy as np
import json

out = Path(__file__).parent / "output143"
a = np.loadtxt(out.parent / "output142/audit.csv", delimiter=",")[96:117]
b = np.loadtxt(out / "m4.csv", delimiter=",")
assert np.array_equal(a[:, 2:4], b[:21, :2])
d = np.c_[a[:, 4], a[:, 9], b[:21, 3]]
sheet = Image.new("RGB", (1200, 676))
for row, h in enumerate([10, 12, 15]):
    for col, p in enumerate([out.parent / "output142" / f"perez_{h}.png", out / f"m4_{h}.png"]):
        im = Image.open(p)
        assert im.size == (1920, 1080)
        if row != 1:
            sheet.paste(im.resize((600, 338), Image.Resampling.LANCZOS), (600 * col, 338 * (row // 2)))
sheet.save(out / "comparison.jpg", quality=94)
(out / "index.html").write_text(
    """<!doctype html><html lang="ja"><meta charset=utf-8><meta name="viewport" content="width=device-width"><title>143 西窓の昼光</title>
<style>body{background:#14181d;color:#eee;font:16px system-ui;margin:2vw}select,input{accent-color:#f6bc59;font:inherit}main{position:relative}img{display:block;width:100%}#after{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}input{width:100%}p{line-height:1.6}</style>
<h2>西窓の昼光　3月7日</h2>
<label>時刻 <select id=h><option>10</option><option>12</option><option>15</option></select> 時 CET</label>　左 142 ／ 右 143
<p id=lux></p><main><img id=before alt=従来><img id=after alt=方向分光></main>
<input type=range aria-label=比較位置 id=r><script>
const data="""
    + json.dumps(d.tolist())
    + """;
function update(){
before.src='../output142/perez_'+h.value+'.png'
after.src='m4_'+h.value+'.png'
lux.innerHTML='鉛直照度（実測 ／ 従来 ／ 改善）'+data.slice((h.value-10)*3,(h.value-9)*3).map((row,i)=>'<br>席 '+(i+1)+'　'+row.map(x=>x.toFixed(1)).join(' ／ ')+' lx').join('')
}
h.onchange=update;r.oninput=()=>after.style.clipPath='inset(0 0 0 '+r.value+'%)'; update()
</script></html>""",
    encoding="utf8",
)
