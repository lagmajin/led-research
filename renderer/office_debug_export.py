"""Export linear EXR and consistent SDR previews of source-isolated debug passes."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
from eye import write_png
from tube_hdr import pixels
mi.set_variant('cuda_ad_spectral')
root=Path(__file__).resolve().parent; names=('tube00','tube01','tube10','tube11','desk','all'); outputs={}; profiles={}
for name in names:
 p=root/f'output-debug80-{name}';rgb=np.load(p/'room_linear.npy');assert rgb.shape==(1080,1920,3) and np.isfinite(rgb).all()
 mi.Bitmap(np.asarray(rgb,dtype=np.float32)).write(str(p/'diffuse_linear.exr'));assert np.array_equal(np.asarray(mi.Bitmap(str(p/'diffuse_linear.exr'))),rgb)
 write_png(p/'diffuse_preview.png',pixels(rgb,20.));outputs[name]=rgb.astype(np.float64);profiles[name]=json.loads((p/'profile.json').read_text())
w=np.array([.2126729,.7151522,.072175]);w/=w.sum();s=sum(outputs[n] for n in names[:-1]);a=outputs['all'];ys=s@w;ya=a@w
print('source_sum_mean_y',f'{ys.mean():.12f}','all_mean_y',f'{ya.mean():.12f}','relative_difference_percent',f'{100*(ys.mean()/ya.mean()-1):+.9f}','pixel_rmse_over_mean',f'{np.sqrt(np.mean((ys-ya)**2))/ya.mean():.9f}')
summary={'sum_mean':float(ys.mean()),'all_mean':float(ya.mean()),'difference_pct':float(100*(ys.mean()/ya.mean()-1)),'pixel_rmse':float(np.sqrt(np.mean((ys-ya)**2))/ya.mean())};(root/'output-debug80-validation'/'source-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
assert abs(ys.mean()/ya.mean()-1)<.03
out=root/'output-debug80-viewer';out.mkdir(exist_ok=True)
html='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>発光体別の拡散パス</title><style>body{background:#181818;color:#eee;text-align:center;font:16px sans-serif}select{font-size:18px;padding:8px}img{max-width:98vw;max-height:78vh}</style><h1>発光体別の拡散反射</h1><select id="sel"><option value="all">全発光体</option><option value="tube00">蛍光管 1</option><option value="tube01">蛍光管 2</option><option value="tube10">蛍光管 3</option><option value="tube11">蛍光管 4</option><option value="desk">卓上灯</option></select><p><img id="img" alt="発光体別の拡散反射パス"></p><p>カメラから最初に当たる面の拡散反射のみ。その後の反射を含みます。光源自体・鏡面から始まる経路は含みません。全画像は同じ露出です。</p><script>let s=document.querySelector('#sel'),i=document.querySelector('#img');function update(){i.src='../output-debug80-'+s.value+'/diffuse_preview.png'}s.onchange=update;update()</script></html>'''
(out/'viewer.html').write_text(html,encoding='utf8');print('viewer',out/'viewer.html')
