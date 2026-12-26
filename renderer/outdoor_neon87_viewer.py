"""Average independent renders, preserve linear EXR, and quantify finite-seed noise."""
from pathlib import Path
import sys,tempfile,json
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
from scipy.ndimage import median_filter,maximum_filter
from eye import write_png,encode
p=Path(__file__).resolve().parent/'output-outdoor87-hdri';x=np.stack([np.load(p/f'pass-{i}.npy') for i in range(8721,8729)]);assert x.shape==(8,1080,1920,3) and np.isfinite(x).all()
raw=x.mean(0);ref=x[4:].mean(0);Y=np.array([.2126,.7152,.0722]);r=ref@Y;mask=(r>1e-7)&(r<.001);denom=r[mask].mean();info={}
for n in (1,2,4):
 a=x[:n].mean(0);err=float(np.sqrt(np.mean(((a@Y)[mask]-r[mask])**2))/denom);info[str(n*1024)]=err;print('spp',n*1024,'versus_independent_4096_rel_rmse',err)
a=x[:4].mean(0);protect=maximum_filter((np.max(a,axis=2)>.002).astype(np.uint8),size=7)>0;m=np.stack([median_filter(a[:,:,k],size=3) for k in range(3)],axis=2);median=np.where(protect[:,:,None],a,m);medianerr=float(np.sqrt(np.mean(((median@Y)[mask]-r[mask])**2))/denom);print('4096_median_versus_independent_4096_rel_rmse',medianerr)
np.save(p/'raw_8192spp.npy',raw);mi.set_variant('cuda_ad_spectral');mi.Bitmap(raw.astype(np.float32)).write(str(p/'raw_8192spp.exr'));write_png(p/'raw.png',encode(np.maximum(raw,0),1000));write_png(p/'onepass.png',encode(np.maximum(x[0],0),1000))
profile=json.loads((p/'profile.json').read_text(encoding='utf8'));summary={'reference':'independent 4096 spp, not ground truth','relative_rmse_by_spp':info,'median_4096_relative_rmse':medianerr,'mask_fraction':float(mask.mean()),'seeds':list(range(8721,8729)),'total_spp':8192,'render_seconds':profile['render_s'],'median_not_used_for_display':True,'display_exposure':1000};print(summary);(p/'noise.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
(p/'viewer.html').write_text('''<!doctype html><meta charset="utf-8"><title>屋外ネオンと路面反射</title><style>body{background:#181818;color:#ddd;font:16px sans-serif;margin:2em}img{max-width:100%}button{padding:.6em;font-size:1em}</style><h1>屋外ネオンサイン</h1><p>CC0レンガ・アスファルト材質と夜景HDRI。発光光束・濡れ面・窓の照明・HDRIの倍率は仮定。フィルタ処理なし。表示上ネオンは飽和します。</p><button onclick="v.src='raw.png'">8192 spp</button><button onclick="v.src='onepass.png'">1024 spp</button><p><img id="v" src="raw.png"></p><p>線形HDR: <a href="raw_8192spp.exr">EXR</a></p>''',encoding='utf8')

# Optional matched-seed neon-off comparison; no assertion that seed pairs share paths.
q=p.parent/'output-outdoor87-noneon4'
files=[q/f'pass-{i}.npy' for i in range(8721,8725)]
if all(f.is_file() for f in files):
 off=np.stack([np.load(f) for f in files]);on=x[:4];on_y=on[:,930:1080,400:1500,:]@Y;off_y=off[:,930:1080,400:1500,:]@Y;d=(on_y-off_y).mean((1,2));write_png(p/'noneon.png',encode(np.maximum(off.mean(0),0),1000))
 data={'roi_pixels_x':[400,1500],'roi_pixels_y':[930,1080],'seeds':list(range(8721,8725)),'spp_per_seed':1024,'linear_y_on_mean':float(on_y.mean()),'linear_y_off_mean':float(off_y.mean()),'linear_y_difference_mean':float(d.mean()),'paired_seed_difference_stderr':float(d.std(ddof=1)/2),'units':'relative linear Y, not calibrated cd/m2'};(p/'neon_ab.json').write_text(json.dumps(data,indent=2),encoding='utf8');print('neon_ab',data)
 viewer=p/'viewer.html';content=viewer.read_text(encoding='utf8').replace('<button onclick="v.src=\'onepass.png\'">1024 spp</button>','<button onclick="v.src=\'onepass.png\'">1024 spp</button><button onclick="v.src=\'noneon.png\'">ネオン消灯</button>');viewer.write_text(content,encoding='utf8')
