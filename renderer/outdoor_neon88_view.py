"""Display-only variants of one linear spectral render."""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import mitsuba as mi
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from eye import encode

cafe='--cafe' in sys.argv
p=Path(__file__).parent/('output-outdoor89-final' if cafe else 'output-outdoor88')
first=8901 if cafe else 8801
stack=np.stack([np.load(p/f'pass-{i}.npy') for i in range(first,first+8)])
raw=stack.mean(0)
mi.set_variant('cuda_ad_spectral')
mi.Bitmap(raw).write(str(p/'linear.exr'))
def save(name,x):
 im=Image.fromarray(encode(x,1))
 im.save(p/(name+'.png'))
 im.resize((800,450)).save(p/(name+'-small.png'))
save('clip',raw*1000)
# Trim extremes across seeds only for display. No spatial median.
x=np.maximum(np.sort(stack,axis=0)[1:-1].mean(0),0)*1550
def display(x):
 peak=x.max(2,keepdims=True)
 white=(peak/(peak+24))**1.45
 return (x+white*(peak-x))/(1+peak)
save('clean',display(x))
glow=.945*x
for weight,sigma in [(.028,4),(.017,15),(.01,50)]:
 glow+=weight*gaussian_filter(x,(sigma,sigma,0),mode='constant')
save('night',display(glow))
print('clip fraction',np.mean(raw[:,:,0]*1000>=1),'peak quantiles',np.percentile(x[:,:,0],[99,99.9,100]))
(p/'viewer.html').write_text("""<!doctype html><meta charset=utf-8><title>OPEN | Neon 88</title>
<style>body{background:#101014;color:white;font:16px system-ui;text-align:center}button,a{padding:.6em;color:white;background:#34343c;border:0;margin:.3em}img{width:100%;max-width:1920px}</style>
<button onclick="v.src='night.png'">散乱あり</button><button onclick="v.src='clean.png'">散乱なし</button><button onclick="v.src='clip.png'">従来表示・単純平均</button><a href="linear.exr">線形EXR</a><p><img id="v" src="night.png"></p>散乱は演出用。新表示は外れ値を除き高輝度を白に寄せています。""",encoding='utf8')

if cafe:
    viewer=p/'viewer.html'
    html=viewer.read_text(encoding='utf8').replace('Neon 88','Neon 89')
    old=p.parent/'output-outdoor88'/'night.png'
    rect=(480,295,1575,605)
    with Image.open(p/'night.png') as im:
        im.crop(rect).save(p/'inside.png')
    if old.exists():
        comparison=Image.new('RGB',(1095,620))
        for k,file in enumerate((old,p/'night.png')):
            with Image.open(file) as im:
                comparison.paste(im.crop(rect),(0,k*310))
        comparison.save(p/'compare.png')
        html=html.replace('<a href=', '''<button onclick="v.src='compare.png'">上 88 ／ 下 89</button><a href=''')
    viewer.write_text(html,encoding='utf8')
