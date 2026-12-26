"""Compare independent seeds and direct-only depth in linear light."""
from pathlib import Path
import numpy as np
from eye import write_png,encode
root=Path(__file__).resolve().parent
M=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
for lamp in ('fluorescent','neon'):
 paths=[root/f'output-lamp-{lamp}-fhd/room_linear.npy',root/f'output-lamp-{lamp}-fhd-depth24/room_linear.npy']+[root/f'output-lamp-{lamp}-fhd-seed{i}/room_linear.npy' for i in range(742,748)]
 images=[np.load(x) for x in paths]; a=np.mean(images[:4],axis=0,dtype=np.float64); b=np.mean(images[4:],axis=0,dtype=np.float64);d=np.load(root/f'output-lamp-{lamp}-fhd-depth2/room_linear.npy').astype(float);avg=(a+b)/2
 ya=a@M[1];yb=b@M[1];y=(ya+yb)/2;mask=y>1e-8
 xyz=avg.mean((0,1))@M.T; xyd=d.mean((0,1))@M.T
 print(lamp,'fullY',f'{xyz[1]:.12f}','directY',f'{xyd[1]:.12f}','indirect_ratio',f'{1-xyd[1]/xyz[1]:.9f}','xy_full',*[f'{v:.9f}' for v in xyz[:2]/xyz.sum()],'xy_direct',*[f'{v:.9f}' for v in xyd[:2]/xyd.sum()],'seed_difference_rmse_over_meanY',f'{np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(y[mask]):.9f}','negative_rgb_fraction',f'{np.mean(np.any(avg<0,axis=2)):.9f}')
 out=root/f'output-lamp-{lamp}-fhd-combined';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype('float32'));write_png(out/'office_preview.png',encode(np.maximum(avg,0),20.))
