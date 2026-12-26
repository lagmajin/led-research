"""Compare scene-linear display transforms and optional illustrative glare."""
from pathlib import Path
import argparse
import numpy as np
from eye import apply_glare,write_png
from display_transform import pixels
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--exposure',type=float,default=4.)
a=p.parse_args(); image=np.load(a.input); assert image.ndim==3 and image.shape[2]==3 and np.isfinite(image).all()
a.output.mkdir(parents=True,exist_ok=True)
for glare in ('off','on'):
    data=np.maximum(image,0) if glare=='off' else apply_glare(image)
    for mode in ('clip','shoulder'):
        write_png(a.output/f'{mode}_{glare}.png',pixels(data,a.exposure,mode))
mask=np.max(image,axis=2)>1.e-6
print('input',a.input,'shape',image.shape,'exposure',a.exposure)
print('scene_pixels',mask.sum(),'clip_any_percent',100*np.mean(np.any(image[mask]*a.exposure>1,axis=1)))
(a.output/'viewer.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>表示変換とグレアの比較</title><style>body{font:16px sans-serif;background:#191919;color:#eee;text-align:center}img{max-width:98vw;max-height:80vh}button{padding:9px 20px;margin:5px;font-size:16px}</style><h1>表示変換とグレア</h1><button id="mode">表示：ハイライト圧縮</button><button id="glare">グレア：オフ</button><p><img id="image" src="shoulder_off.png" alt="レンダリング画像"></p><p>同じ線形画像・露出から生成。圧縮は表示向けの調整で、肉眼応答の測定値ではありません。グレアの強さは仮定です。</p><script>let mode="shoulder",glare="off";const img=document.getElementById("image"),m=document.getElementById("mode"),g=document.getElementById("glare");function update(){img.src=mode+"_"+glare+".png";m.textContent="表示："+(mode=="shoulder"?"ハイライト圧縮":"クリップ");g.textContent="グレア："+(glare=="on"?"オン":"オフ")}m.onclick=()=>{mode=mode=="clip"?"shoulder":"clip";update()};g.onclick=()=>{glare=glare=="on"?"off":"on";update()}</script></html>''',encoding='utf-8')
print('output',a.output.resolve())
