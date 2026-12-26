"""Optional OptiX denoising; independent-half comparison in scene-linear RGB."""
from pathlib import Path
import time
import numpy as np
import office_realistic
import mitsuba as mi
root=Path(__file__).resolve().parent;mi.set_variant('cuda_ad_spectral');Y=np.array([.2126729,.7151522,.0721750]);Y/=Y.sum()
def mean(mode,seeds):return np.mean([np.load(root/f'output-mixed-{mode}-seed{s}/room_linear.npy') for s in seeds],axis=0,dtype=np.float64)
a=mean('ceiling',range(830,834))+mean('desk',range(830,838));b=mean('ceiling',range(834,838))+mean('desk',range(838,846));full=(a+b)/2
h,w,_=a.shape;den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(w,h));start=time.perf_counter()
def run(x):return np.asarray(den(mi.Bitmap(np.maximum(x,0).astype(np.float32)))).astype(np.float64)
da=run(a);elapsed_a=time.perf_counter()-start;start=time.perf_counter();dfull=run(full);elapsed_full=time.perf_counter()-start
ya=a@Y;yb=b@Y;yda=da@Y;yf=full@Y;yd=dfull@Y;mask=yb>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &= mask
for label,m in [('all',mask),('desk_roi',roi)]:
 base=np.mean(yb[m]);raw=np.sqrt(np.mean((ya[m]-yb[m])**2))/base;after=np.sqrt(np.mean((yda[m]-yb[m])**2))/base;bias=100*(np.mean(yda[m])/np.mean(ya[m])-1);delta=np.sqrt(np.mean((yd[m]-yf[m])**2))/np.mean(yf[m]);print(label,'raw_vs_independent_rmse',f'{raw:.9f}','denoised_vs_independent_rmse',f'{after:.9f}','denoised_half_mean_change_percent',f'{bias:+.9f}','full_denoised_change_rmse',f'{delta:.9f}')
print('input_negative_rgb_fraction',f'{np.mean(np.any(full<0,axis=2)):.9f}','denoise_half_seconds',f'{elapsed_a:.6f}','denoise_full_seconds',f'{elapsed_full:.6f}','albedo_normal_guides false','filter gaussian')
out=root/'output-mixed-denoised-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',dfull.astype(np.float32));assert np.isfinite(dfull).all()
