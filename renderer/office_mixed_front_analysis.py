"""Accumulate front-facing light passes and independently test the approximation."""
from pathlib import Path
import time
import numpy as np
import cupy as cp
root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.0721750]);Y/=Y.sum()
ys=cp.asarray(Y,dtype=cp.float32)
def bilateral(img):
 x=cp.asarray(img,dtype=cp.float32);h,w,_=x.shape;guide=cp.log(cp.maximum(x@ys,1e-6));xp=cp.pad(x,((2,2),(2,2),(0,0)),mode='edge');gp=cp.pad(guide,((2,2),(2,2)),mode='edge');num=cp.zeros_like(x);den=cp.zeros((h,w),dtype=cp.float32)
 for dy in range(-2,3):
  for dx in range(-2,3):
   g=gp[2+dy:2+dy+h,2+dx:2+dx+w];v=(g-guide)/.3;weight=cp.exp(-.5*(dx*dx+dy*dy+v*v));num+=xp[2+dy:2+dy+h,2+dx:2+dx+w]*weight[:,:,None];den+=weight
 smooth=num/den[:,:,None];luminance=x@ys;blend=cp.clip((.01-luminance)/.005,0,1);return cp.asnumpy(x+(smooth-x)*blend[:,:,None])
items={}
for mode,seeds in [('ceiling',range(860,864)),('desk',range(870,878)),('both',range(880,882))]:
 arr=[np.load(root/f'output-mixed-front-{mode}/pass-{s}.npy') for s in seeds];mid=len(arr)//2;a=np.mean(arr[:mid],axis=0,dtype=np.float64);b=np.mean(arr[mid:],axis=0,dtype=np.float64);avg=(a+b)/2;items[mode]=(a,b,avg)
 ya=a@Y;yb=b@Y;ym=(ya+yb)/2;mask=ym>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
 print(mode,'spp',len(arr)*1024,'mean_y',f'{ym.mean():.12f}','half_rmse_over_mean_y',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(ym[mask]):.9f}','roi_mean_y',f'{ym[roi].mean():.12f}','roi_half_rmse_over_mean_y',f'{np.sqrt(np.mean((ya[roi]-yb[roi])**2))/np.mean(ym[roi]):.9f}')
 out=root/f'output-mixed-front-{mode}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype(np.float32))
ceiling=items['ceiling'][2];desk=items['desk'][2];direct=items['both'][2];summed=ceiling+desk;ysum=summed@Y;ydirect=direct@Y;mask=ysum>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
print('sum_vs_direct','mean_bias_percent',f'{100*(ydirect.mean()/ysum.mean()-1):+.9f}','rmse_over_mean_y',f'{np.sqrt(np.mean((ydirect[mask]-ysum[mask])**2))/np.mean(ysum[mask]):.9f}','roi_rmse_over_mean_y',f'{np.sqrt(np.mean((ydirect[roi]-ysum[roi])**2))/np.mean(ysum[roi]):.9f}')
start=time.perf_counter();test=bilateral(items['desk'][0]);dt=time.perf_counter()-start;ref=items['desk'][1]@Y;raw=items['desk'][0]@Y;filt=test@Y;dm=ref>1e-8;dr=np.zeros(dm.shape,bool);dr[700:1050,1300:1850]=True;dr &=dm
for name,m in [('all',dm),('desk_roi',dr)]:
 print('filter',name,'raw_vs_independent_rmse',f'{np.sqrt(np.mean((raw[m]-ref[m])**2))/np.mean(ref[m]):.9f}','filtered_vs_independent_rmse',f'{np.sqrt(np.mean((filt[m]-ref[m])**2))/np.mean(ref[m]):.9f}','mean_change_percent',f'{100*(filt[m].mean()/raw[m].mean()-1):+.9f}')
print('filter_first_seconds',f'{dt:.6f}','blend_full_below_y .005','no_filter_above_y .01')
filtered=bilateral(desk);bright=(desk@Y)>=.01;protected_diff=float(np.max(np.abs(filtered[bright]-desk.astype(np.float32)[bright]))) if np.any(bright) else 0.;print('protected_bright_pixels',int(bright.sum()),'max_rgb_difference',f'{protected_diff:.12e}');assert protected_diff==0.
alternate=ceiling+filtered
for mode,img in [('sum',summed),('desk-filtered',filtered),('sum-filtered',alternate)]:
 out=root/f'output-mixed-front-{mode}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',np.asarray(img,dtype=np.float32))
