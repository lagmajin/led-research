from pathlib import Path
import sys, tempfile
sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'))
import numpy as np
import mitsuba as mi
mi.set_variant('cuda_ad_spectral')
import office_light
v=office_light.read_profile()
for gamma in (0,30,45,60,75):
 print('theta',gamma,'C0',office_light.intensity_np(v,gamma,0),'C90',office_light.intensity_np(v,gamma,90))
office_light.register()
s=mi.load_dict({'type':'scene','integrator':{'type':'path','max_depth':4},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[0,-3,2],target=[0,0,0],up=[0,0,1]),'film':{'type':'hdrfilm','width':32,'height':32}}, 'floor':{'type':'rectangle','bsdf':{'type':'diffuse'}},'light':{'type':'rectangle','to_world':mi.ScalarTransform4f.translate([0,0,1]) @ mi.ScalarTransform4f.rotate([1,0,0],180), 'emitter':{'type':'office_measured_area','nested_emitter':{'type':'area','radiance':{'type':'uniform','value':1.}}}}})
office_light.prepare_scene(s)
a=np.array(mi.render(s,spp=8,seed=2));print('smoke result mean,max',a.mean(),a.max());assert np.isfinite(a).all() and a.mean()>0
# Check the actual JIT-compiled plugin against independent NumPy interpolation.
em=s.emitters()[0]
gamma=np.repeat(np.arange(0.,90.01,2.5),7)
phi=np.tile(np.arange(0.,91.,15),37)
r=np.deg2rad(gamma);p=np.deg2rad(phi)
w=mi.Vector3f(mi.Float(np.sin(r)*np.cos(p)),mi.Float(np.sin(r)*np.sin(p)),mi.Float(-np.cos(r)))
actual=np.array(em.angular_factor(w))*np.cos(r)
expected=office_light.intensity_np(v,gamma,phi)
assert np.max(np.abs(actual-expected))<2e-5
print('GPU angular interpolation max absolute intensity error',np.max(np.abs(actual-expected)))
# Piecewise-linear C-plane interpolation gives an azimuth mean of (C0+C90)/2.
th=np.linspace(0,np.pi/2,10001); f=office_light.intensity_np(v,th*180/np.pi,45)
ratio=2*np.trapezoid(f*np.sin(th),th)
print('total down flux versus equal-nadir Lambert source',ratio)
assert 0<ratio<1
print('assert: passed')
# Direct-light estimator compared to surface quadrature at center of 2x2 square.
import drjit as dr
rng=np.random.default_rng(7001); n=200000; sample=rng.random((2,n),dtype=np.float32)
it=dr.zeros(mi.Interaction3f,n);it.p=mi.Point3f(0,0,0);it.wavelengths=mi.Spectrum(500)
ds,weight=em.sample_direction(it,mi.Point2f(mi.Float(sample[0]),mi.Float(sample[1])),True)
values=np.array(weight)[0]*np.array(ds.d.z)
est=values.mean();se=values.std(ddof=1)/np.sqrt(n)
g=(np.arange(1000)+.5)*.002-1;x,y=np.meshgrid(g,g);dist=np.sqrt(1+x*x+y*y);mu=1/dist
ang=np.arccos(mu)*180/np.pi; az=np.arctan2(np.abs(y),np.abs(x))*180/np.pi
quad=np.mean(office_light.intensity_np(v,ang,az)*mu/(dist*dist))*4
print('direct irradiance quadrature',quad,'sample mean',est,'stderr',se,'samples',n,'seed 7001')
assert abs(est-quad)<5*se
