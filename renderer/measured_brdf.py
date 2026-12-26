"""Nearest measured spectral BRDF with explicit angular-domain extension."""
from pathlib import Path
import csv
import numpy as np

class MeasuredBRDF:
 def __init__(self,path):
  with Path(path).open(encoding='utf8',newline='') as f:
   r=csv.DictReader(f); fields=r.fieldnames; rows=list(r)
  self.wave=np.array([float(s[1:]) for s in fields[5:]])
  self.values=np.array([[float(row[s]) for s in fields[5:]] for row in rows])
  if not np.isfinite(self.values).all(): raise ValueError('non-finite measured BRDF')
  self.negatives=np.count_nonzero(self.values<0);self.values=np.maximum(self.values,0)
  ti=np.array([float(x['theta_in']) for x in rows]);to=np.array([float(x['theta_out']) for x in rows]);pi=np.array([float(x['phi_in']) for x in rows]);po=np.array([float(x['phi_out']) for x in rows])
  d=np.abs((po-pi+180)%360-180)
  self.gi=np.arange(0,73,3.);self.go=np.arange(0,67.51,2.5);self.gp=np.arange(0,181,5.)
  self.lookup=np.empty((len(self.gi),len(self.go),len(self.gp)),np.int32)
  for i,a in enumerate(self.gi):
   for j,b in enumerate(self.go):
    weight=np.sin(np.radians(min(a,b)))
    dist=(ti[:,None]-a)**2+(to[:,None]-b)**2+(weight*(d[:,None]-self.gp[None,:]))**2
    self.lookup[i,j]=np.argmin(dist,axis=0)
  print('spectral_brdf_rows',len(rows),'negative_values_clipped',self.negatives,'theta_domain',f'{ti.max():.1f}',f'{to.max():.1f}')
 def evaluate(self,wo,wi,wave):
  ti=np.degrees(np.arccos(np.clip(wi[:,2],0,1)));to=np.degrees(np.arccos(np.clip(wo[:,2],0,1)))
  ai=np.degrees(np.arctan2(wi[:,1],wi[:,0]));ao=np.degrees(np.arctan2(wo[:,1],wo[:,0]));dp=np.abs((ai-ao+180)%360-180)
  i=np.clip(np.rint(ti/3).astype(int),0,len(self.gi)-1);j=np.clip(np.rint(to/2.5).astype(int),0,len(self.go)-1);k=np.clip(np.rint(dp/5).astype(int),0,len(self.gp)-1)
  # Isotropic table: wi and wo are expressed in local tangent coordinates.
  row=self.lookup[i,j,k];q=np.clip(np.searchsorted(self.wave,wave,side='right')-1,0,len(self.wave)-2)
  f=(wave-self.wave[q])/(self.wave[q+1]-self.wave[q]);return self.values[row,q]*(1-f)+self.values[row,q+1]*f
