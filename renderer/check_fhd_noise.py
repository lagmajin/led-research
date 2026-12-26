from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
names=['output-acuvivid-fhd','output-acuvivid-fhd-512-seed651','output-acuvivid-fhd-2048','output-acuvivid-fhd-2048-seed651']
a,b,c,d=[np.load(p/name/'room_xyz.npy',mmap_mode='r')[:,:,1] for name in names]
assert a.shape==b.shape==c.shape==d.shape==(1080,1920)
mask=(np.minimum(np.minimum(a,b),np.minimum(c,d))>0.005)&(np.maximum(np.maximum(a,b),np.maximum(c,d))<.15)
mean=(a+b+c+d)[mask].mean()/4;v512=(a-b)[mask];v2048=(c-d)[mask];sd512=np.sqrt(np.mean(v512*v512)/2);sd2048=np.sqrt(np.mean(v2048*v2048)/2)
print(f'count={mask.sum()} mean_Y={mean:.9f} sigma512={sd512:.9f} sigma2048={sd2048:.9f} sigma_ratio={sd512/sd2048:.9f} relative512={sd512/mean:.9f} relative2048={sd2048/mean:.9f}')
assert np.isfinite([mean,sd512,sd2048]).all() and sd2048<sd512
print('assert: passed')
