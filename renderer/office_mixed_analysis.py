"""Measure independent-seed convergence and mixed-light superposition."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.0721750]);Y/=Y.sum()
images={}
for mode,seeds in [('ceiling',range(830,838)),('desk',range(830,846)),('both',range(850,854))]:
 arr=[np.load(root/f'output-mixed-{mode}-seed{s}/room_linear.npy') for s in seeds]
 images[mode]=arr
 mean=np.mean(arr,axis=0,dtype=np.float64);half=len(arr)//2;a=np.mean(arr[:half],axis=0,dtype=np.float64);b=np.mean(arr[half:],axis=0,dtype=np.float64);ya=a@Y;yb=b@Y;ym=(ya+yb)/2;mask=ym>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &= mask
 print(mode,'spp',len(arr)*1024,'mean_y',f'{ym.mean():.12f}','half_spp_diff_rmse_over_mean_y',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(ym[mask]):.9f}','roi_mean_y',f'{ym[roi].mean():.12f}','roi_half_diff_rmse_over_mean_y',f'{np.sqrt(np.mean((ya[roi]-yb[roi])**2))/np.mean(ym[roi]):.9f}')
 out=root/f'output-mixed-{mode}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',mean.astype(np.float32))
a=np.mean(images['ceiling'],axis=0,dtype=np.float64);b=np.mean(images['desk'],axis=0,dtype=np.float64);direct=np.mean(images['both'],axis=0,dtype=np.float64);mixed=a+b
ys=mixed@Y;yd=direct@Y;mask=ys>1e-8;roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &= mask
h0=np.mean(images['ceiling'][:4],axis=0,dtype=np.float64)+np.mean(images['desk'][:8],axis=0,dtype=np.float64)
h1=np.mean(images['ceiling'][4:],axis=0,dtype=np.float64)+np.mean(images['desk'][8:],axis=0,dtype=np.float64)
hy0=h0@Y;hy1=h1@Y
print('mixed_half_difference_rmse_over_mean_y',f'{np.sqrt(np.mean((hy0[mask]-hy1[mask])**2))/np.mean(ys[mask]):.9f}','mixed_roi_half_difference_rmse_over_mean_y',f'{np.sqrt(np.mean((hy0[roi]-hy1[roi])**2))/np.mean(ys[roi]):.9f}')
print('linear_sum_vs_direct mean_bias_percent',f'{100*(yd.mean()/ys.mean()-1):+.9f}','rmse_over_mean_y',f'{np.sqrt(np.mean((yd[mask]-ys[mask])**2))/np.mean(ys[mask]):.9f}','roi_rmse_over_mean_y',f'{np.sqrt(np.mean((yd[roi]-ys[roi])**2))/np.mean(ys[roi]):.9f}','roi_y_sum',f'{ys[roi].mean():.12f}','roi_y_direct',f'{yd[roi].mean():.12f}')
out=root/'output-mixed-sum-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',mixed.astype(np.float32))
