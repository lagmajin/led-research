from pathlib import Path
import sys,tempfile,json
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
from scipy.ndimage import median_filter,maximum_filter
from eye import write_png,encode
root=Path(__file__).parent;p=root/'output-outdoor86-fhd';x=np.stack([np.load(p/f'pass-{i}.npy') for i in range(8601,8605)]);raw=x.mean(0);a=x[:2].mean(0);b=x[2:].mean(0);Y=np.array([.2126,.7152,.0722]);r=b@Y;mask=(r>1e-7)&(r<.001);ratio=float(np.sqrt(np.mean(((a@Y)[mask]-r[mask])**2))/r[mask].mean());print('half_independent_rel_rmse',ratio,'mask_fraction',mask.mean())
source=maximum_filter((np.max(raw,axis=2)>.004).astype(np.uint8),size=7)>0;filtered=np.stack([median_filter(raw[:,:,k],size=3) for k in range(3)],axis=2);filtered=np.where(source[:,:,None],raw,filtered)
mi.set_variant('cuda_ad_spectral');den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920,1080));img=np.asarray(den(mi.Bitmap(np.maximum(filtered,0)*1000)))/1000
np.save(p/'raw_4096spp.npy',raw);write_png(p/'raw.png',encode(np.maximum(raw,0),1000));write_png(p/'filtered.png',encode(np.maximum(img,0),1000))
(p/'viewer.html').write_text('''<!doctype html><meta charset="utf-8"><title>屋外ネオンの試作</title><style>body{background:#181818;color:#ddd;font:16px sans-serif;margin:2em}img{max-width:100%}button{padding:.6em;font-size:1em}</style><h1>屋外ネオンサイン：試作</h1><p>Gettyの相対スペクトル、文字・屋外形状・光束1200 lmは仮定。表示フィルタは近似で、発光部はクリップします。</p><button onclick="v.src='filtered.png'">低ノイズ表示</button><button onclick="v.src='raw.png'">未処理4096 spp</button><p><img id="v" src="filtered.png"></p>''',encoding='utf8')
(p/'noise.json').write_text(json.dumps({'half_independent_rel_rmse':ratio,'compared_fraction':float(mask.mean()),'samples_per_half':2048,'reference':'independent noisy half','display':'3x3 median and OptiX, not physically validated','display_exposure':1000},indent=2),encoding='utf8')
