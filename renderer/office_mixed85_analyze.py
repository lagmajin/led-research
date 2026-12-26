"""Reproducible independent-seed FHD convergence and optional display filter."""
from pathlib import Path
import sys,tempfile,json,time
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
from scipy.ndimage import median_filter,maximum_filter
from eye import write_png,encode
root=Path(__file__).parent;out=root/'output-mixed85-viewer';out.mkdir(exist_ok=True)
paths=[root/'output-mixed84-both'/f'pass-{i}.npy' for i in range(8401,8405)]+[root/'output-mixed85-both'/f'pass-{i}.npy' for i in range(8501,8513)]
assert len(paths)==16 and all(p.is_file() for p in paths)
x=np.stack([np.load(p) for p in paths]);assert x.shape==(16,1080,1920,3) and np.isfinite(x).all();raw=x.mean(axis=0,dtype=np.float64).astype('float32');a=x[:8].mean(axis=0,dtype=np.float64);b=x[8:].mean(axis=0,dtype=np.float64);Y=np.array([.2126,.7152,.0722]);reference=b@Y;mask=(reference>1e-6)&(reference<.001);denom=reference[mask].mean()
metrics={}
for n in (1,2,4,8):
 img=x[:n].mean(axis=0,dtype=np.float64);y=img@Y;metrics[str(n*1024)]=float(np.sqrt(np.mean((y[mask]-reference[mask])**2))/denom)
 print('spp',n*1024,'vs_independent_8192_rmse_over_mean',metrics[str(n*1024)])
def filt(im):
 v=np.maximum(im,0)@Y;protect=maximum_filter((v>.002).astype('uint8'),size=7)>0;m=np.stack([median_filter(im[:,:,k],size=3,mode='nearest') for k in range(3)],axis=2);return np.where(protect[:,:,None],im,m)
f=filt(raw);af=filt(a);r=np.sqrt(np.mean(((af@Y)[mask]-reference[mask])**2))/denom;delta=100*((f@Y)[mask].mean()/(raw@Y)[mask].mean()-1)
print('8192_median_vs_independent_8192_rmse_over_mean',r,'full_median_mean_change_pct',delta,'masked_fraction',mask.mean())
mi.set_variant('cuda_ad_spectral');den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920,1080));t=time.perf_counter();z=np.asarray(den(mi.Bitmap(np.maximum(f,0)*1000))).astype(np.float32)/1000;print('optix_seconds',time.perf_counter()-t)
np.save(out/'raw_16384spp.npy',raw);np.save(out/'median_16384spp.npy',f.astype(np.float32));write_png(out/'raw.png',encode(np.maximum(raw,0),1000));write_png(out/'filtered.png',encode(np.maximum(z,0),1000));write_png(out/'previous4096.png',encode(np.maximum(x[:4].mean(axis=0),0),1000))
profile=json.loads((root/'output-mixed85-both/profile.json').read_text(encoding='utf8'));older=json.loads((root/'output-mixed84-both/profile.json').read_text(encoding='utf8'))
summary={'total_spp':16384,'spp_per_pass':1024,'seeds':[8401,8402,8403,8404]+list(range(8501,8513)),'relative_rmse_vs_independent_8192':metrics,'median_8192_rmse':float(r),'median_16384_mean_luminance_change_percent':float(delta),'fraction_of_pixels_compared':float(mask.mean()),'reference':'independent 8192 spp, not ground truth','metrics_exclude_optix':True,'scene_seed_render_seconds':older['render_seconds']+profile['render_seconds'],'filter':'source-protected 3x3 median and OptiX display only','exposure':1000}
(out/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
(out/'viewer.html').write_text('''<!doctype html><meta charset="utf-8"><title>複合照明・ノイズ比較</title><style>body{background:#181818;color:#ddd;font:16px sans-serif;margin:2em}img{max-width:100%}button{padding:.6em;font-size:1em}</style><h1>実測配光LED＋卓上灯</h1><p>天井LEDは実測IESとSPD、卓上灯は400 lm仮定。露出固定。フィルタは細部を消しうるため、生画像と比較できます。</p><button onclick="v.src='filtered.png'">16384 spp・表示用フィルタ</button><button onclick="v.src='raw.png'">16384 spp・生画像</button><button onclick="v.src='previous4096.png'">4096 spp・生画像</button><p><img id="v" src="filtered.png"></p>''',encoding='utf8')
