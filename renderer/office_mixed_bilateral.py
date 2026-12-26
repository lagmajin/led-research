"""Optional local bilateral smoothing, tested against independent seeds; not unbiased."""
from pathlib import Path
import time
import numpy as np
import cupy as cp
root=Path(__file__).resolve().parent
Y=cp.asarray([.2126729,.7151522,.0721750],dtype=cp.float32);Y/=Y.sum()
def bilateral(img):
 x=cp.asarray(img,dtype=cp.float32);h,w,_=x.shape;guide=cp.log(cp.maximum(x@Y,1e-6));xp=cp.pad(x,((2,2),(2,2),(0,0)),mode='edge');gp=cp.pad(guide,((2,2),(2,2)),mode='edge');num=cp.zeros_like(x);den=cp.zeros((h,w),dtype=cp.float32)
 for dy in range(-2,3):
  for dx in range(-2,3):
   g=gp[2+dy:2+dy+h,2+dx:2+dx+w];z=(g-guide)/.3;weight=cp.exp(-.5*((dx*dx+dy*dy)/1.0+z*z));num+=xp[2+dy:2+dy+h,2+dx:2+dx+w]*weight[:,:,None];den+=weight
 return cp.asnumpy(num/den[:,:,None])
arr=[np.load(root/f'output-mixed-desk-seed{i}/room_linear.npy') for i in range(830,846)];a=np.mean(arr[:8],axis=0,dtype=np.float32);b=np.mean(arr[8:],axis=0,dtype=np.float32);start=time.perf_counter();da=bilateral(a);dt=time.perf_counter()-start;Ynp=cp.asnumpy(Y);ya=a@Ynp;yb=b@Ynp;yd=da@Ynp;mask=yb>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
for name,m in [('all',mask),('desk_roi',roi)]:
 raw=np.sqrt(np.mean((ya[m]-yb[m])**2))/np.mean(yb[m]);after=np.sqrt(np.mean((yd[m]-yb[m])**2))/np.mean(yb[m]);bias=100*(np.mean(yd[m])/np.mean(ya[m])-1);print(name,'raw_vs_independent',f'{raw:.9f}','bilateral_vs_independent',f'{after:.9f}','mean_change_pct',f'{bias:+.9f}')
print('GPU_bilateral_seconds',f'{dt:.6f}','radius_pixels 2','spatial_sigma 1','log_luminance_sigma .3','epsilon 1e-6')

full=np.mean(arr,axis=0,dtype=np.float32);start=time.perf_counter();filtered=bilateral(full);elapsed=time.perf_counter()-start;ceiling=np.load(root/'output-mixed-ceiling-fhd/room_linear.npy');raw=full+ceiling;mixed=filtered+ceiling
raw_y=raw@Ynp;new_y=mixed@Ynp;mask=raw_y>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
for name,m in [('all',mask),('desk_roi',roi)]:
 print(name,'full_filtered_minus_raw_y_rmse_over_mean',f'{np.sqrt(np.mean((new_y[m]-raw_y[m])**2))/np.mean(raw_y[m]):.9f}','mean_change_pct',f'{100*(np.mean(new_y[m])/np.mean(raw_y[m])-1):+.9f}')
print('full_filter_seconds',f'{elapsed:.6f}')
for name,data in [('desk-filtered',filtered),('sum-filtered',mixed)]:
 out=root/f'output-mixed-{name}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',data.astype(np.float32))
