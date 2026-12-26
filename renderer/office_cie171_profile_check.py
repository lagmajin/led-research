"""Validate measured-profile interpolation in NumPy and JIT independently."""
from pathlib import Path
import sys,tempfile
import numpy as np
try:import mitsuba as mi
except ImportError:
 sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'));import mitsuba as mi
import office_cie171_profile as p
mi.set_variant('cuda_ad_mono');tab,lm=p.load();p.register(mi,tab)
s=mi.load_dict({'type':'scene','light':{'type':'cie171_profile_point','index':0,'azimuth_sign':-1,'nested_emitter':{'type':'point','position':[0,0,1],'intensity':1.}}});e=s.emitters()[0]
rng=np.random.default_rng(73001);d=rng.normal(size=(2048,3));d/=np.linalg.norm(d,axis=1)[:,None];d[:4]=[[0,0,-1],[1,0,0],[0,1,0],[0,0,1]]
a=p.intensity(tab,0,d);b=np.asarray(e.factor(mi.Vector3f(mi.Float(d[:,0]),mi.Float(d[:,1]),mi.Float(d[:,2]))),dtype=float)
print('angle_samples',len(d),'seed',73001,'gpu_vs_numpy_max_abs_cd',np.max(np.abs(a-b)));assert np.max(np.abs(a-b))<5e-4
u=np.deg2rad(np.arange(37)*5);phi=np.deg2rad(np.arange(12)*30);flux=2*np.pi*np.trapezoid(tab.mean(axis=1)*np.sin(u)[None,:],u,axis=1)
print('tabulated_quadrature_flux_lm',flux,'header_luminous_flux_lm',lm,'ratio',flux/lm)
assert np.allclose(flux/lm,.995569205742,atol=1e-8)
print('ISYM0 C0=+Y C90=-X assumed, bilinear interpolation and full-sphere flux passed')
# Verify end-to-end emitter sampling at a receiver, including inverse square.
import drjit as dr
it=dr.zeros(mi.Interaction3f,4);pt=np.array([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,.3,0.]])
it.p=mi.Point3f(mi.Float(pt[:,0]),mi.Float(pt[:,1]),mi.Float(pt[:,2]))
ds,weight=e.sample_direction(it,mi.Point2f(.5,.5),True)
weighted=np.asarray(weight,dtype=float).reshape(-1)*np.asarray(ds.d.z,dtype=float)
vector=pt-np.array([0.,0.,1.]);length=np.linalg.norm(vector,axis=1)
expected=p.intensity(tab,0,vector)*(-vector[:,2])/length**3
print('point_sample_irradiance_numpy',expected,'gpu',weighted,'max_abs',np.max(np.abs(weighted-expected)))
assert np.max(np.abs(weighted-expected))<5e-4
