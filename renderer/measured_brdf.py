"""Measured spectral BRDF: precomputed inverse-distance angular interpolation."""
from pathlib import Path
import csv
import numpy as np

class MeasuredBRDF:
 def __init__(self,path,method='idw',train_mask=None):
  with Path(path).open(encoding='utf8',newline='') as f:
   reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
  if train_mask is not None: rows=[r for r,keep in zip(rows,train_mask) if keep]
  if method not in ('nearest','idw'): raise ValueError('unknown interpolation method')
  self.method=method
  self.wave=np.array([float(s[1:]) for s in fields[5:]])
  self.values=np.array([[float(row[s]) for s in fields[5:]] for row in rows])
  if not np.isfinite(self.values).all() or len(rows)<12: raise ValueError('invalid measured BRDF')
  self.negatives=np.count_nonzero(self.values<0);self.values=np.maximum(self.values,0)
  ti=np.array([float(x['theta_in']) for x in rows]);to=np.array([float(x['theta_out']) for x in rows]);pi=np.array([float(x['phi_in']) for x in rows]);po=np.array([float(x['phi_out']) for x in rows]);d=np.abs((po-pi+180)%360-180)
  self.gi=np.arange(0,73,3.);self.go=np.arange(0,67.51,2.5);self.gp=np.arange(0,181,5.)
  self.lookup=np.empty((len(self.gi),len(self.go),len(self.gp)),np.int32)
  if method=='idw': self.table=np.empty((*self.lookup.shape,len(self.wave)),np.float32)
  for i,a in enumerate(self.gi):
   for j,b in enumerate(self.go):
    weight=np.sin(np.radians(min(a,b)))
    dist=(ti[:,None]-a)**2+(to[:,None]-b)**2+(weight*(d[:,None]-self.gp[None,:]))**2
    self.lookup[i,j]=np.argmin(dist,axis=0)
    if method=='idw':
     indices=np.argpartition(dist,11,axis=0)[:12].T
     ds=np.take_along_axis(dist.T,indices,axis=1)
     zero=ds<1e-20;has_zero=zero.any(axis=1)
     weights=1/np.sqrt(np.maximum(ds,1e-20));weights[has_zero]=zero[has_zero]
     weights/=weights.sum(axis=1,keepdims=True)
     self.table[i,j]=np.einsum('pk,pkw->pw',weights,self.values[indices])
  print('spectral_brdf_rows',len(rows),'negative_values_clipped',self.negatives,'method',method,'theta_domain',f'{ti.max():.1f}',f'{to.max():.1f}')
 def evaluate(self,wo,wi,wave):
  ti=np.degrees(np.arccos(np.clip(wi[:,2],0,1)));to=np.degrees(np.arccos(np.clip(wo[:,2],0,1)))
  ai=np.degrees(np.arctan2(wi[:,1],wi[:,0]));ao=np.degrees(np.arctan2(wo[:,1],wo[:,0]));dp=np.abs((ai-ao+180)%360-180)
  q=np.clip(np.searchsorted(self.wave,wave,side='right')-1,0,len(self.wave)-2);fw=(wave-self.wave[q])/(self.wave[q+1]-self.wave[q])
  if self.method=='nearest':
   i=np.clip(np.rint(ti/3).astype(int),0,len(self.gi)-1);j=np.clip(np.rint(to/2.5).astype(int),0,len(self.go)-1);k=np.clip(np.rint(dp/5).astype(int),0,len(self.gp)-1)
   row=self.lookup[i,j,k];return self.values[row,q]*(1-fw)+self.values[row,q+1]*fw
  coords=[np.clip(ti/3,0,len(self.gi)-1),np.clip(to/2.5,0,len(self.go)-1),np.clip(dp/5,0,len(self.gp)-1)]
  lo=[np.minimum(np.floor(x).astype(int),size-2) for x,size in zip(coords,self.lookup.shape)];fr=[x-l for x,l in zip(coords,lo)]
  result=np.zeros(len(wave))
  for di in (0,1):
   for dj in (0,1):
    for dk in (0,1):
     i,j,k=lo[0]+di,lo[1]+dj,lo[2]+dk
     weight=(fr[0] if di else 1-fr[0])*(fr[1] if dj else 1-fr[1])*(fr[2] if dk else 1-fr[2])
     result+=weight*((1-fw)*self.table[i,j,k,q]+fw*self.table[i,j,k,q+1])
  return result
