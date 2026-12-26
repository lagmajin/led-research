"""Average eight independent FHD monitor-and-glass renderings."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent; y=np.array([.2126729,.7151522,.0721750]);y/=y.sum()
for lamp in ('fluorescent','neon'):
 imgs=[np.load(root/f'output-ends-asset-{lamp}-seed{i}/room_linear.npy') for i in range(790,798)]
 a=np.mean(imgs[:4],axis=0,dtype=np.float64);b=np.mean(imgs[4:],axis=0,dtype=np.float64);avg=(a+b)/2;ya=a@y;yb=b@y;v=(ya+yb)/2;mask=v>1e-8
 print(lamp,'paired_4096spp_difference_rmse_relative_y',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(v[mask]):.9f}','mean_y',f'{v.mean():.12f}')
 out=root/f'output-ends-asset-{lamp}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype(np.float32))
