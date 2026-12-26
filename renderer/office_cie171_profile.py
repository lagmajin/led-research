"""CIE 171 CFL photometric point emitter, twelve measured C planes.

Normalisation is cd/klm times measured lamp lumens / 1000. C0 = +Y; the C90 sign is configurable because the sign is not explicit
in the room source. Default C90 = -X follows a right-handed rotation. Other angles interpolated bilinearly, with full 0--180 gamma.
"""
from pathlib import Path
import numpy as np
import hashlib
from office_cie171_photo_fetch import DATA_SHA
DATA=Path(__file__).resolve().parent/'local-data/cie171'
def load():
 table=[];lumens=[]
 for i in range(1,5):
  p=DATA/f'CIE_171_test_cases_CFL_Lum{i}.ldt';b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==DATA_SHA[i-1];l=b.decode('latin-1').splitlines()
  assert [int(l[j]) for j in (2,3,5)]==[0,12,37]
  assert np.allclose(np.array(l[42:54],dtype=float),np.arange(12)*30)
  assert np.allclose(np.array(l[54:91],dtype=float),np.arange(37)*5)
  v=np.array(l[91:],dtype=float).reshape(12,37);assert np.isfinite(v).all() and np.all(v>=0)
  lm=float(l[28]);lumens.append(lm);table.append(v*lm/1000.)
 return np.array(table),np.array(lumens)
def intensity(table,index,direction,azimuth_sign=-1):
 d=np.asarray(direction,dtype=float);d=d/np.linalg.norm(d,axis=-1,keepdims=True)
 theta=np.rad2deg(np.arccos(np.clip(-d[...,2],-1,1)));phi=np.mod(np.rad2deg(np.arctan2(azimuth_sign*d[...,0],d[...,1])),360.)
 gi=np.minimum(np.floor(theta/5).astype(int),35);gt=theta/5-gi
 ci=np.floor(phi/30).astype(int)%12;ct=phi/30-np.floor(phi/30);cj=(ci+1)%12;v=table[index]
 return (1-ct)*((1-gt)*v[ci,gi]+gt*v[ci,gi+1])+ct*((1-gt)*v[cj,gi]+gt*v[cj,gi+1])
def register(mi,table):
 import drjit as dr
 vals=[mi.Float(np.asarray(v,dtype=np.float32).reshape(-1)) for v in table]
 class ProfilePoint(mi.Emitter):
  def __init__(self,props):
   mi.Emitter.__init__(self,props);self.nested=props['nested_emitter'];self.index=int(props['index']);self.azimuth_sign=int(props['azimuth_sign']);self.m_flags=self.nested.flags()
  def factor(self,w):
   gamma=dr.acos(dr.clip(-w.z,-1,1))*(180/np.pi)/5;g0=dr.minimum(mi.UInt32(gamma),35);gt=gamma-mi.Float(g0)
   phi=dr.atan2(self.azimuth_sign*w.x,w.y)*(180/np.pi);phi=dr.select(phi<0,phi+360,phi);u=phi/30;c0=mi.UInt32(u)%12;ct=u-mi.Float(c0);c1=(c0+1)%12
   v=vals[self.index];a=dr.gather(mi.Float,v,c0*37+g0);b=dr.gather(mi.Float,v,c0*37+g0+1);c=dr.gather(mi.Float,v,c1*37+g0);d=dr.gather(mi.Float,v,c1*37+g0+1)
   return (1-ct)*((1-gt)*a+gt*b)+ct*((1-gt)*c+gt*d)
  def sample_direction(self,it,sample,active):
   ds,weight=self.nested.sample_direction(it,sample,active);return ds,weight*self.factor(-ds.d)
  def eval_direction(self,it,ds,active):return self.nested.eval_direction(it,ds,active)*self.factor(-ds.d)
  def pdf_direction(self,it,ds,active):return self.nested.pdf_direction(it,ds,active)
  def eval(self,si,active):return self.nested.eval(si,active)
  def sample_ray(self,time,sample1,sample2,sample3,active):
   ray,weight=self.nested.sample_ray(time,sample1,sample2,sample3,active);return ray,weight*self.factor(ray.d)
  def bbox(self):return self.nested.bbox()
  def to_string(self):return 'CIE171 measured-profile point'
 mi.register_emitter('cie171_profile_point',lambda props:ProfilePoint(props))
