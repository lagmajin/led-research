"""Average four 1024-spp runs per view; compare independent half means."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.0721750]);Y/=Y.sum()
for name in ('fluorescent','neon','lounge'):
 images=[np.load(root/f'output-quality-{name}-seed{i}/room_linear.npy') for i in range(810,814)]
 a=np.mean(images[:2],axis=0,dtype=np.float64);b=np.mean(images[2:],axis=0,dtype=np.float64);avg=(a+b)/2; ya=a@Y;yb=b@Y;yc=(ya+yb)/2;mask=yc>1e-8
 print(name,'paired_2048spp_difference_rmse_relative_y',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(yc[mask]):.9f}','mean_y',f'{yc.mean():.12f}')
 out=root/f'output-quality-{name}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype(np.float32))
