"""Test a guarded bilateral preview against an independent two-pass reference."""
from pathlib import Path
import time,json
import numpy as np
import cupy as cp
import office_realistic
import mitsuba as mi
from eye import write_png
from tube_hdr import pixels
mi.set_variant('cuda_ad_spectral');root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.072175]);Y/=Y.sum();ys=cp.asarray(Y,dtype=cp.float32)
def bilateral(img):
 x=cp.asarray(img,dtype=cp.float32);h,w,_=x.shape;guide=cp.log(cp.maximum(x@ys,1e-6));xp=cp.pad(x,((2,2),(2,2),(0,0)),mode='edge');gp=cp.pad(guide,((2,2),(2,2)),mode='edge');num=cp.zeros_like(x);den=cp.zeros((h,w),dtype=cp.float32)
 for dy in range(-2,3):
  for dx in range(-2,3):
   g=gp[2+dy:2+dy+h,2+dx:2+dx+w];v=(g-guide)/.3;weight=cp.exp(-.5*(dx*dx+dy*dy+v*v));num+=xp[2+dy:2+dy+h,2+dx:2+dx+w]*weight[:,:,None];den+=weight
 smooth=num/den[:,:,None];luminance=x@ys;blend=cp.clip((.01-luminance)/.005,0,1);return cp.asnumpy(x+(smooth-x)*blend[:,:,None])
a=np.mean([np.load(root/f'output-pbr81-both/pass-{s}.npy') for s in (960,961)],axis=0,dtype=np.float64);b=np.mean([np.load(root/f'output-pbr81-extra/pass-{s}.npy') for s in (962,963)],axis=0,dtype=np.float64)
t=time.perf_counter();filtered=bilateral(a);dt=time.perf_counter()-t;ref=b@Y;raw=a@Y;f=filtered@Y;mask=ref>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
summary={}
for name,m in [('all',mask),('desk',roi)]:
 summary[name]={'raw':float(np.sqrt(np.mean((raw[m]-ref[m])**2))/np.mean(ref[m])),'filtered':float(np.sqrt(np.mean((f[m]-ref[m])**2))/np.mean(ref[m])),'mean_change_percent':float(100*(f[m].mean()/raw[m].mean()-1))}
 print(name,'raw_rmse_over_mean',f'{np.sqrt(np.mean((raw[m]-ref[m])**2))/np.mean(ref[m]):.9f}','filtered_rmse_over_mean',f'{np.sqrt(np.mean((f[m]-ref[m])**2))/np.mean(ref[m]):.9f}','mean_change_pct',f'{100*(f[m].mean()/raw[m].mean()-1):+.9f}')
(root/'output-pbr81-filter-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print('first_filter_seconds',f'{dt:.6f}')
full=(a+b)/2;flt=bilateral(full);bright=(full@Y)>=.01;err=np.max(np.abs(flt[bright]-full.astype(np.float32)[bright]));print('protected_max_rgb_difference',err);assert err==0
out=root/'output-pbr81-filtered-4k';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',flt);mi.Bitmap(flt).write(str(out/'room_linear.exr'));write_png(out/'preview.png',pixels(flt,20))
