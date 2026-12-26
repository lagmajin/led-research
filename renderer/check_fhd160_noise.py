from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
names=['output-fhd160-4096-seed650','output-fhd160-4096-seed651','output-fhd160-8192-seed650','output-fhd160-8192-seed651']
A,B,C,D=[np.load(p/name/'room_xyz.npy',mmap_mode='r') for name in names]
a,b,c,d=[x[:,:,1] for x in (A,B,C,D)]
assert a.shape==b.shape==c.shape==d.shape==(1080,1920)
mask=(np.minimum(np.minimum(a,b),np.minimum(c,d))>0.005)&(np.maximum(np.maximum(a,b),np.maximum(c,d))<.15)
mean=(a+b+c+d)[mask].mean()/4;v1=(a-b)[mask];v2=(c-d)[mask];sd1=np.sqrt(np.mean(v1*v1)/2);sd2=np.sqrt(np.mean(v2*v2)/2)
local1=np.abs(v1)/(np.maximum((a[mask]+b[mask])*.5,1e-30)*np.sqrt(2));local2=np.abs(v2)/(np.maximum((c[mask]+d[mask])*.5,1e-30)*np.sqrt(2))
print(f'count={mask.sum()} mean_Y={mean:.9f} sigma4096={sd1:.9f} sigma8192={sd2:.9f} sigma_ratio={sd1/sd2:.9f} relative4096={sd1/mean:.9f} relative8192={sd2/mean:.9f}')
print(f'pixel_relative_4096_median={np.median(local1):.9f} p95={np.quantile(local1,.95):.9f} pixel_relative_8192_median={np.median(local2):.9f} p95={np.quantile(local2,.95):.9f}')
for count,left,right in ((4096,A,B),(8192,C,D)):
 left=left[mask].astype(np.float64);right=right[mask].astype(np.float64);average=((left+right)/2).mean(axis=0);sigma=np.sqrt(np.mean((left-right)**2,axis=0)/2);xy_l=left[:,:2]/left.sum(axis=1)[:,None];xy_r=right[:,:2]/right.sum(axis=1)[:,None];delta=np.linalg.norm(xy_l-xy_r,axis=1)/np.sqrt(2)
 print(f'color_samples={count} rel_sigma_X={sigma[0]/average[0]:.9f} rel_sigma_Y={sigma[1]/average[1]:.9f} rel_sigma_Z={sigma[2]/average[2]:.9f} xy_difference_median={np.median(delta):.9f} xy_difference_p95={np.quantile(delta,.95):.9f}')
assert np.isfinite([mean,sd1,sd2]).all() and sd2<sd1
print('assert: passed')
