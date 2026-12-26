"""AcuVivid LM-79 IES mapped to a uniform tested-size planar LED face."""
from pathlib import Path
import numpy as np
import photometry
HERE=Path(__file__).resolve().parent
IES=HERE/'local-data/acuvivid.ies'
SPD=HERE/'local-data/acuvivid.csv'
CMF=HERE.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv'
AREA=.29845*.0127
POS=[(x,y,20.86) for x in (2.19,4.39) for y in (20.59,22.09)]

def calibration():
 p=photometry.IESFullTypeC(IES); assert p.quarter and np.allclose(p.vertical,np.arange(361)*.5) and np.allclose(p.horizontal,np.arange(5)*22.5)
 gamma=np.deg2rad(p.vertical); phi=np.deg2rad(p.horizontal)
 flux=4*np.trapezoid(np.trapezoid(p.values*np.sin(gamma)[None,:],gamma,axis=1),phi)
 spd=np.loadtxt(SPD,delimiter=',');cmf=np.loadtxt(CMF,delimiter=',');w=np.arange(380.,731.);s=np.interp(w,spd[:,0],spd[:,1]);y=np.interp(w,cmf[:,0],cmf[:,2]);f=683*np.trapezoid(s*y,w)
 return p,float(flux),w,s,float(f)

def register():
 import mitsuba as mi, drjit as dr
 p,_,_,_,_=calibration(); tab=mi.Float(p.values.astype(np.float32).ravel()); i0=float(p.values[0,0])
 class LED(mi.Emitter):
  def __init__(self,props):
   mi.Emitter.__init__(self,props);self.nested_emitter=props['nested_emitter'];self.m_flags=self.nested_emitter.flags()
  def prepare(self):
   self._shape=self.get_shape();self.nested_emitter.set_shape(self._shape)
  def factor(self,w):
   mu=dr.maximum(-w.z,0.);g=dr.clip(dr.acos(dr.clip(mu,0.,1.))*(360./np.pi),0.,180.);j=dr.minimum(mi.UInt32(g),179);b=g-mi.Float(j)
   c=dr.atan2(dr.abs(w.y),dr.abs(w.x))*(180./np.pi)/22.5;i=dr.minimum(mi.UInt32(c),3);a=c-mi.Float(i)
   q00=dr.gather(mi.Float,tab,i*361+j);q01=dr.gather(mi.Float,tab,i*361+j+1);q10=dr.gather(mi.Float,tab,(i+1)*361+j);q11=dr.gather(mi.Float,tab,(i+1)*361+j+1)
   value=((1-a)*((1-b)*q00+b*q01)+a*((1-b)*q10+b*q11))/i0
   return dr.select(mu>1e-6,value/dr.maximum(mu,1e-6),0.)
  def eval(self,si,active):return self.nested_emitter.eval(si,active)*self.factor(si.to_world(si.wi))
  def sample_direction(self,it,sample,active):
   ds,weight=self.nested_emitter.sample_direction(it,sample,active);return ds,weight*self.factor(-ds.d)
  def eval_direction(self,it,ds,active):return self.nested_emitter.eval_direction(it,ds,active)*self.factor(-ds.d)
  def pdf_direction(self,it,ds,active):return self.nested_emitter.pdf_direction(it,ds,active)
  def sample_ray(self,time,sample1,sample2,sample3,active):
   ray,weight=self.nested_emitter.sample_ray(time,sample1,sample2,sample3,active);return ray,weight*self.factor(ray.d)
  def bbox(self):return self.nested_emitter.bbox()
  def to_string(self):return 'AcuVividMeasuredArea[]'
 mi.register_emitter('acuvivid_measured83',lambda props:LED(props))

def prepare_scene(scene):
 for emitter in scene.emitters():
  if hasattr(emitter,'prepare'):emitter.prepare()

def add_lights(scene,mode,mi):
 p,flux,w,spd,spdlm=calibration();scale=(p.values[0,0]/AREA if mode=='measured' else flux/(np.pi*AREA))/spdlm
 rad={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(map(str,spd*scale))}
 for n,(x,y,z) in enumerate(POS):
  face={'type':'rectangle','to_world':mi.ScalarTransform4f.translate([x,y,z]) @ mi.ScalarTransform4f.rotate([1,0,0],180) @ mi.ScalarTransform4f.scale([.0127/2,.29845/2,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}
  area={'type':'area','radiance':rad};face['emitter']={'type':'acuvivid_measured83','nested_emitter':area} if mode=='measured' else area
  scene[f'measured_led_{n}']=face
  scene[f'measured_backing_{n}']={'type':'cube','to_world':mi.ScalarTransform4f.translate([x,y,z+.002]) @ mi.ScalarTransform4f.scale([.0127/2,.29845/2,.0015]),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':.3}}}
 print('IES flux',flux,'lm per unit; SPD 380-730 integral',spdlm,'lm; nadir',p.values[0,0],'cd; face area',AREA,'m2; mode',mode,flush=True)
