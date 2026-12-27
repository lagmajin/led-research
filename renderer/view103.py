"""Standalone on/off viewer."""

from pathlib import Path

out = Path(__file__).resolve().parent / "output103"
(out / "index.html").write_text(
    """<!doctype html><html lang=ja><meta charset=utf-8><title>103 店舗の反射とカメラ</title>
<style>body{background:#14171a;color:#f3ede6;font:15px system-ui;text-align:center}button,select,a{background:#343a40;color:white;padding:9px;border:0;font:inherit;margin:5px}button.active{background:#196557}img{display:block;max-width:100%;max-height:73vh;margin:10px auto}img.zoom{max-width:none;max-height:none}p{margin:.4em}</style>
<button>1 全OFF</button><button>2 Glintのみ</button><button>3 光学のみ</button><button>4 両方ON</button><br>
<label><input id=g type=checkbox>Glint</label>
<select id=l><option value=raw>PSFなし</option><option value=psf>実測630 nm共通</option><option value=two>実測2波長・比較用</option><option value=analytic>camera-research 解析式 F16</option></select>
<label><input id=v type=checkbox>広域迷光</label>
<select id=r><option value="">全景</option><option value="-bottle">瓶</option><option value="-wood">木部</option><option value="-lamp">乳白球</option></select><a id=hdr>EXR</a>
<img id=pic alt="店舗の比較"><p>数字キーで切替、クリックで等倍。Glintと迷光はチェックで個別に操作。256 spp・表示露出固定。</p>
<p>PSFはHAIP BlackBox、迷光はCanon EOS 20Dの別測定による近似。2波長版の青は550 nmで代用。</p>
<script>
const b=document.querySelectorAll('button')
function draw(){
v.disabled=l.value==='analytic';if(v.disabled)v.checked=false
const mode=v.checked?({raw:'scatter',psf:'both',two:'two-veil'})[l.value]:l.value
let k=(g.checked?'on-':'off-')+mode
pic.src=k+r.value+'.png';hdr.href=k+'.exr'
b.forEach((x,i)=>x.classList.toggle('active',i===['off-raw','on-raw','off-both','on-both'].indexOf(k)))
}
function preset(i){g.checked=!!(i%2);l.value=i>=2?'psf':'raw';v.checked=i>=2;draw()}
b.forEach((x,i)=>x.onclick=()=>preset(i))
g.onchange=l.onchange=v.onchange=r.onchange=draw
pic.onclick=()=>pic.classList.toggle('zoom')
onkeydown=e=>{if(/^[1-4]$/.test(e.key))preset(+e.key-1)}
preset(3)</script></html>""",
    encoding="utf8",
)
