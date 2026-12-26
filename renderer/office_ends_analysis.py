"""Combine independent 1024-spp runs, compare two halves and previous ideal tube."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.0721750]);Y/=Y.sum()
for lamp in ('fluorescent','neon'):
 imgs=[np.load(root/f'output-ends-{lamp}-seed{i}/room_linear.npy') for i in range(770,786)];a=np.mean(imgs[:8],axis=0,dtype=np.float64);b=np.mean(imgs[8:],axis=0,dtype=np.float64);avg=(a+b)/2;prev=np.load(root/f'output-tube-{lamp}-fhd/room_linear.npy');ya=a@Y;yb=b@Y;yc=avg@Y;yp=prev@Y;mask=yc>1e-8
 print(lamp,'half_difference_rmse_rel',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(yc[mask]):.9f}','mean_Y',f'{np.mean(yc):.12f}','previous_mean_Y',f'{np.mean(yp):.12f}','change_percent',f'{100*(np.mean(yc)/np.mean(yp)-1):+.9f}','linear_difference_rmse_rel',f'{np.sqrt(np.mean((yc[mask]-yp[mask])**2))/np.mean(yc[mask]):.9f}')
 out=root/f'output-ends-{lamp}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype(np.float32))
