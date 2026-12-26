"""Matched-seed comparison and four-pass preview of authored material maps."""
from pathlib import Path
import numpy as np
import json
import office_realistic
import mitsuba as mi
from eye import write_png
from tube_hdr import pixels
mi.set_variant('cuda_ad_spectral');root=Path(__file__).resolve().parent
items={'previous':[root/f'output-optimized79-both/pass-{i}.npy' for i in (960,961)],'authored-2k':[root/f'output-pbr81-both/pass-{i}.npy' for i in (960,961)],'authored-4k':[root/f'output-pbr81-both/pass-{i}.npy' for i in (960,961)]+[root/f'output-pbr81-extra/pass-{i}.npy' for i in (962,963)]}
imgs={}
for name,paths in items.items():
 arr=[np.load(p) for p in paths];img=np.mean(arr,axis=0,dtype=np.float64);imgs[name]=img
 out=root/f'output-pbr81-{name}';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',img.astype(np.float32));mi.Bitmap(img.astype(np.float32)).write(str(out/'room_linear.exr'));write_png(out/'preview.png',pixels(img,20))
w=np.array([.2126729,.7151522,.072175]);w/=w.sum();a=imgs['previous']@w;b=imgs['authored-2k']@w;print('matched_2048_spp_previous_mean_y',f'{a.mean():.12f}','authored_mean_y',f'{b.mean():.12f}','mean_change_percent',f'{100*(b.mean()/a.mean()-1):+.9f}','pixel_rms_difference_over_mean',f'{np.sqrt(np.mean((a-b)**2))/a.mean():.9f}')
summary={'previous_mean_y':float(a.mean()),'new_mean_y':float(b.mean()),'change_percent':float(100*(b.mean()/a.mean()-1)),'rms_over_mean':float(np.sqrt(np.mean((a-b)**2))/a.mean())};(root/'output-pbr81-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
out=root/'output-pbr81-viewer';out.mkdir(exist_ok=True);html='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>机とテーブルの材質比較</title><style>body{background:#181818;color:#eee;text-align:center;font:16px sans-serif}button{font-size:18px;padding:8px}img{max-width:98vw;max-height:80vh}</style><h1>机とテーブルの材質比較</h1><button id="toggle"></button><p><img id="img" alt="材質比較"></p><p>同じ照明と視点、各2048 spp。違いは机・テーブルの材質で、法線マップは未使用です。</p><script>let m='authored-2k',t=document.querySelector('#toggle'),i=document.querySelector('#img');function u(){i.src='../output-pbr81-'+m+'/preview.png';t.textContent=m==='previous'?'従来の一様な光沢':'粗さ・金属度テクスチャ'}t.onclick=()=>{m=m==='previous'?'authored-2k':'previous';u()};u()</script></html>''';(out/'viewer.html').write_text(html,encoding='utf8');print('viewer',out/'viewer.html')
