"""Aggregate independent equal-spp linear images and report pairwise noise."""
from pathlib import Path
import argparse
import numpy as np
from eye import write_png
from display_transform import pixels
p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--exposure',type=float,default=20);a=p.parse_args()
if len(a.inputs)<2 or len(a.inputs)%2: p.error('need an even number of independent passes')
n=len(a.inputs);groups=[]
for paths in (a.inputs[:n//2],a.inputs[n//2:]):
 acc=None
 for f in paths:
  x=np.load(f);assert x.ndim==3 and x.shape[2]==3 and np.isfinite(x).all()
  if acc is None: acc=np.zeros_like(x,dtype=np.float64)
  assert x.shape==acc.shape;acc+=x
 groups.append(acc/len(paths))
g0,g1=groups;mean=(g0+g1)*.5;coef=np.array([.2126,.7152,.0722]);l0=g0@coef;l1=g1@coef;lm=(l0+l1)*.5;mask=lm>1e-4;delta=l0-l1
rmse=np.sqrt(np.mean(delta[mask]**2));print('independent_groups',n//2,'passes each, pixels',mask.sum(),'mean',lm[mask].mean(),'rmse',rmse,'rmse_over_mean',rmse/lm[mask].mean());print('abs_delta_percentiles',np.percentile(np.abs(delta[mask]),[50,95,99]),'max',np.max(np.abs(delta[mask])))
a.output.mkdir(exist_ok=True,parents=True);np.save(a.output/'room_linear.npy',mean.astype(np.float32));write_png(a.output/'shoulder.png',pixels(mean,a.exposure,'shoulder'));print('output',a.output.resolve())
