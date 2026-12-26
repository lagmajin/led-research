from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
r=Path(__file__).parent;o=r/'output-measured83-viewer';o.mkdir(exist_ok=True)
a=np.genfromtxt(r/'output-measured83-ies/illuminance.csv',delimiter=',',names=True);b=np.genfromtxt(r/'output-measured83-ies-seed2/illuminance.csv',delimiter=',',names=True);c=np.genfromtxt(r/'output-measured83-lambert/illuminance.csv',delimiter=',',names=True);v=(a['illuminance_lx']+b['illuminance_lx'])/2
canvas=Image.new('RGB',(1410,530),'white');draw=ImageDraw.Draw(canvas)
for k,(z,title,lo,hi) in enumerate(zip([v,c['illuminance_lx'],v-c['illuminance_lx']],['Measured IES (2 seeds)','Equal-flux Lambert (1 seed)','IES minus Lambert'],[0,0,-5],[70,70,5])):
 ox=10+470*k;draw.text((ox,5),title,fill='black')
 for row in range(7):
  for col in range(7):
   val=z[row*7+col];t=np.clip((val-lo)/(hi-lo),0,1);color=(int(255*t),int(180*(1-abs(2*t-1))),int(255*(1-t)));x=ox+col*60;y=35+(6-row)*60;draw.rectangle((x,y,x+59,y+59),fill=color);draw.text((x+5,y+24),f'{val:.1f}',fill='white' if t<.4 else 'black')
canvas.save(o/'grid.png')
(o/'viewer.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>実測配光のオフィス比較</title><style>body{background:#181818;color:#ddd;font:16px sans-serif;margin:2em}img{max-width:100%}button{font-size:1em;padding:.5em;margin:.3em}</style><h1>実測配光と同光束ランバートの比較</h1><p>同じオフィス、4本のLED、固定表示露出。実測の光度表から発光面への変換は近似。卓上灯は消灯。画像の点状ノイズが残る。</p><button onclick="v.src='../output-measured83-ies/preview.png'">実測IES：生画像</button><button onclick="v.src='../output-measured83-lambert/preview.png'">ランバート：生画像</button><button onclick="v.src='../output-measured83-measured-denoised.png'">実測IES：OptiX表示用</button><p><img id="v" src="../output-measured83-measured-denoised.png"></p><h2>机上49点（lx）</h2><p>シミュレーションであり実測照度ではありません。2種類の間接光の標本数は同一ではありません。</p><img src="grid.png"></html>''',encoding='utf8')
print(o/'viewer.html')
