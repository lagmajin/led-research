from pathlib import Path
import sys,tempfile,json,time
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
from scipy.ndimage import median_filter,maximum_filter
from eye import write_png,encode
root=Path(__file__).parent;out=root/'output-mixed84-viewer';out.mkdir(exist_ok=True)
x=np.stack([np.load(root/'output-mixed84-both'/f'pass-{i}.npy') for i in range(8401,8405)]).astype(np.float32)
raw=x.mean(axis=0);lum=np.maximum(x,0)@np.array([.2126,.7152,.0722]);med=np.median(lum,axis=0);protected=maximum_filter((med>.002).astype('uint8'),size=7)>0
# 3x3 median acts only in display output; protects bright emitter neighborhoods.
# It is nonlinear and can erase thin texture, so keep the raw linear image.
def display_filter(a):
 Y=np.maximum(a,0)@np.array([.2126,.7152,.0722]);protect=maximum_filter((Y>.002).astype('uint8'),size=7)>0
 filtered=np.stack([median_filter(a[:,:,k],size=3,mode='nearest') for k in range(3)],axis=2)
 return np.where(protect[:,:,None],a,filtered)
filtered=display_filter(raw)
mi.set_variant('cuda_ad_spectral');h,w,_=raw.shape;den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(w,h));t=time.perf_counter();z=np.asarray(den(mi.Bitmap(np.maximum(filtered,0)*1000))).astype(np.float32)/1000;print('optix_seconds',time.perf_counter()-t)
np.save(out/'raw_4096spp.npy',raw);np.save(out/'filtered_4096spp.npy',filtered);np.save(out/'denoised_4096spp.npy',z)
write_png(out/'raw.png',encode(np.maximum(raw,0),1000));write_png(out/'filtered.png',encode(np.maximum(z,0),1000))
a=x[:2].mean(0);b=x[2:].mean(0);fa=display_filter(a);yy=np.array([.2126,.7152,.0722]);ref=b@yy;region=(ref>1e-6)&(ref<.001);R=lambda q:float(np.sqrt(np.mean((q[region]-ref[region])**2))/np.mean(ref[region]));base=R(a@yy);after=R(fa@yy);delta=float((filtered@yy)[region].mean()/(raw@yy)[region].mean()-1);print('half_vs_noisy_half_rel_rmse_raw',base,'filtered',after,'filtered_mean_change_pct',delta*100)
(out/'metrics.json').write_text(json.dumps({'spp_per_pass':1024,'seeds':[8401,8402,8403,8404],'raw_total_spp':4096,'half_vs_noisy_half_relative_rmse_raw':base,'half_vs_noisy_half_relative_rmse_filtered':after,'mean_linear_y_change_pct_region':delta*100,'filter':'3x3 median with bright-source mask then OptiX without guides, display-only','reference':'independent noisy second half, not ground truth; RMSE test excludes OptiX','exposure':1000},indent=2),encoding='utf8')
(out/'viewer.html').write_text('''<!doctype html><meta charset="utf-8"><title>実測LEDと卓上灯</title><style>body{background:#181818;color:#ddd;font:16px sans-serif;margin:2em}img{max-width:100%}button{padding:.6em;font-size:1em}</style><h1>実測LED＋卓上灯</h1><p>天井LED: 実測IES/SPD、卓上灯: 400 lmの仮定、CIE A。露出固定。低ノイズ表示は中央値＋OptiXの近似で、細部を失う可能性あり。線形元画像も保存。</p><button onclick="v.src='filtered.png'">低ノイズ表示</button><button onclick="v.src='raw.png'">未処理4096 spp</button><p><img id="v" src="filtered.png"></p>''',encoding='utf8')
