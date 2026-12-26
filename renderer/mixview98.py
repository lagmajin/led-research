"""Build a local linear-light mixer and the full-resolution design views."""

from view92 import np, root, mi, Image, show, encode, json, cv2
from design98 import adapt
import base64

p = root / "output98-design"


def mask_for(folder):
    x = np.mean(
        [np.load(root / folder / f"pass-{i}.npy") for i in (180002, 180003)], axis=0
    )
    return (
        cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA)
        @ [0.2126, 0.7152, 0.0722]
        < 0.0008
    )


mask = mask_for("output98-rfull") & mask_for("output98-design")
stats = {}
for variant in ["orig", "design"]:
    d = root / f"output98-{variant}-mix"
    names = ["globe", "pool", "strip", "tube", "outside"] + (
        ["wash"] if variant == "design" else []
    )

    def read(k):
        return np.load(d / (k + ".npy"))

    def Y(x):
        return x @ [0.2126, 0.7152, 0.0722]

    a = Y(read("all"))

    def ratio(x):
        return Y(x)[mask].mean() / a[mask].mean()

    groups = [read(k) for k in names]
    stats[variant] = dict(
        groups={k: float(ratio(v)) for k, v in zip(names, groups)},
        higher=1 - ratio(read("depth2")),
        total=ratio(sum(groups)),
        mask=mask.mean(),
    )
    print(
        variant,
        mask.mean(),
        a[mask].mean(),
        dict(zip(names, map(float, map(ratio, groups)))),
        1 - ratio(read("depth2")),
        ratio(sum(groups)),
    )
    data = base64.b64encode(np.stack(groups).astype("<f4").tobytes()).decode()
    (d / "index.html").write_text(
        """<!doctype html><meta charset=utf-8><title>Light Mix 98</title>
<style>body{background:#171819;color:white;margin:2em;font:16px sans-serif}canvas{width:min(95%,980px)}button,input{margin:5px;vertical-align:middle}</style>
<h2>Light Mix · MODE · 640×360 / 32 spp</h2>
<canvas width=640 height=360></canvas><div id=panel></div>
<button onclick="solo(-1)">全灯に戻す</button><label><input type=checkbox checked id=wb onchange="draw()">WB 3800 K</label>
<p>各ボタンで単独表示。反射込みの線形画像を合成。外光には屋外の光源も含む。</p>
<script>
const a=new Float32Array(Uint8Array.from(atob('DATA'),s=>s.charCodeAt(0)).buffer),
m=MATRIX,c=document.querySelector('canvas').getContext('2d'),im=c.createImageData(640,360),n=640*360,
labels=['乳白球','天井','棚','ネオン','外光','壁面スポット'].slice(0,a.length/n/3);
panel.innerHTML=labels.map((x,i)=>'<div><button onclick="solo('+i+')">'+x+'</button><input type=range min=0 max=3 step=.05 value=1 oninput="draw()"><output></output></div>').join('');
let sliders=[...panel.querySelectorAll('input')];
function solo(i){sliders.forEach((s,j)=>s.value=+(i<0||i===j));draw()}
function draw(){
let w=sliders.map(s=>{s.nextSibling.value=s.value;return +s.value}),b=wb.checked;
for(let i=0;i<n;i++){
let r=0,g=0,h=0;
for(let j=0;j<w.length;j++){let t=3*(i+j*n);r+=w[j]*a[t];g+=w[j]*a[t+1];h+=w[j]*a[t+2]}
let rgb=[r,g,h].map((v,k)=>925*Math.max(0,b?r*m[0][k]+g*m[1][k]+h*m[2][k]:v)),p=Math.max(...rgb),s=Math.log1p(p*2.1),f=p/(p+42);
for(let k=0;k<3;k++){let x=s/(1.32+s)*(rgb[k]/(p+1e-9)*(1-f)+f);im.data[4*i+k]=255*(x<.0031308?12.92*x:1.055*x**(1/2.4)-.055)}
im.data[4*i+3]=255}
c.putImageData(im,0,0)}
draw()</script>""".replace("MODE", variant)
        .replace("MATRIX", json.dumps(adapt(np.eye(3)).tolist()))
        .replace("DATA", data),
        encoding="utf8",
    )
(p / "mix.json").write_text(json.dumps(stats, indent=2))
files = sorted(p.glob("pass-*.npy"))
if files:
    y = sum(np.load(f) for f in files) / len(files)
    print(len(files), y.shape)
    mi.Bitmap(y).write(str(p / "linear.exr"))
    wb = show(adapt(y))
    noise = np.mean(
        [np.mean((show(adapt(np.load(f))) - wb) ** 2, axis=2) for f in files], axis=0
    )
    weight = np.clip(cv2.blur(noise, (5, 5)) * 35, 0, 1)[:, :, None]
    smooth = wb * (1 - weight) + cv2.bilateralFilter(wb, 7, 0.22, 1.7) * weight
    for name, img in [("warm", show(y)), ("wb", show(adapt(y))), ("smooth", smooth)]:
        im = Image.fromarray(encode(img, 1))
        im.save(p / (name + ".png"))
        im.resize((800, 450)).save(p / (name + "-small.png"))
