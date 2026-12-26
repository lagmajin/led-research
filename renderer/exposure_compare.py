"""Compare two display exposures from one saved scene-linear RGB image."""
from pathlib import Path
import argparse
import numpy as np
from eye import encode,write_png
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--low',type=float,default=4);p.add_argument('--high',type=float,default=8);a=p.parse_args()
if not np.isfinite([a.low,a.high]).all() or min(a.low,a.high)<=0:p.error('exposures must be positive finite values')
image=np.load(a.input,allow_pickle=False)
if image.ndim!=3 or image.shape[2]!=3 or not np.isfinite(image).all():p.error('expected finite H×W×3 linear RGB')
a.output.mkdir(parents=True,exist_ok=True);base=np.maximum(image,0);write_png(a.output/'exposure_low.png',encode(base,a.low));write_png(a.output/'exposure_high.png',encode(base,a.high))
html='''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>露出の比較</title><style>body{background:#191919;color:white;font:16px sans-serif;text-align:center}img{max-width:95vw;max-height:78vh}button{font-size:18px;padding:10px 24px;margin:10px}</style><h1>同じ線形画像の露出比較</h1><button id="toggle"></button><p><img id="view" src="exposure_low.png" alt="室内レンダリングの露出比較"></p><p>光の計算は共通です。材質データの出典と測定条件を確認してください。</p><script>let high=false;const b=document.getElementById('toggle'),i=document.getElementById('view');function update(){i.src=high?'exposure_high.png':'exposure_low.png';b.textContent=high?'現在：露出 HIGH':'現在：露出 LOW'}b.onclick=()=>{high=!high;update()};update()</script></html>'''
(a.output/'viewer.html').write_text(html,encoding='utf8');print('output',a.output.resolve(),'low',a.low,'high',a.high)
