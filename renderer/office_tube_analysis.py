"""Average 16 independent 1024-spp images and report pairwise Y noise."""
from pathlib import Path
import numpy as np
from eye import write_png,encode
root=Path(__file__).resolve().parent; Y=np.array([.2126729,.7151522,.0721750]); X=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
for lamp in ('fluorescent','neon'):
 im=[np.load(root/f'output-tube-{lamp}-seed{i}/room_linear.npy') for i in range(750,766)];groups=[np.mean(im[i:i+4],axis=0,dtype=np.float64) for i in range(0,16,4)];a=(groups[0]+groups[1])/2;b=(groups[2]+groups[3])/2;avg=(a+b)/2;mask=avg@Y>1e-8
 def diff(a,b):
  ya=a@Y;yb=b@Y;return np.sqrt(np.mean((ya[mask]-yb[mask])**2))/np.mean(((ya+yb)/2)[mask])
 xyz=avg.mean(axis=(0,1))@X.T
 print(lamp,'paired_diff_4096spp_relative_Y',f'{diff(groups[0],groups[1]):.9f}','paired_diff_8192spp_relative_Y',f'{diff(a,b):.9f}','Y_mean',f'{xyz[1]:.12f}','xy',*[f'{x:.9f}' for x in xyz[:2]/xyz.sum()],'negative_rgb_fraction',f'{np.mean(np.any(avg<0,axis=2)):.9f}',flush=True)
 out=root/f'output-tube-{lamp}-fhd';out.mkdir(exist_ok=True);np.save(out/'room_linear.npy',avg.astype(np.float32));write_png(out/'preview.png',encode(np.maximum(avg,0),20.))
