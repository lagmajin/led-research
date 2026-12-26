import sys,tempfile
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
mi.set_variant('cuda_ad_spectral')
s=mi.load_dict({'type':'scene','integrator':{'type':'path','max_depth':4},'env':{'type':'constant','radiance':{'type':'uniform','value':1.}}})
n=262144;rng=np.random.default_rng(321);uv=rng.random((n,2),dtype=np.float32);wl=rng.random(n,dtype=np.float32);r=np.sqrt(uv[:,0]);p=2*np.pi*uv[:,1];ray=mi.Ray3f();ray.o=mi.Point3f(0,0,0);ray.d=mi.Vector3f(mi.Float(r*np.cos(p)),mi.Float(r*np.sin(p)),mi.Float(np.sqrt(1-uv[:,0])));ray.wavelengths,weight=mi.sample_rgb_spectrum(mi.sample_shifted(mi.Float(wl)));sampler=mi.load_dict({'type':'independent'});sampler.seed(321,n);v,_=s.integrator().sample(s,sampler,ray);xyz=mi.spectrum_to_xyz(v*weight,ray.wavelengths);Y=np.asarray(xyz[1]);print('flat_spectrum_y_mean',Y.mean(),'stderror',Y.std()/np.sqrt(n),'expected 1');assert abs(Y.mean()-1)<.005

import office_measured83_source as src
p,flux,w,spd,spdlm=src.calibration();src.register()
s=mi.load_dict({'type':'scene','light':{'type':'rectangle','to_world':mi.ScalarTransform4f.rotate([1,0,0],180),'emitter':{'type':'acuvivid_measured83','nested_emitter':{'type':'area','radiance':{'type':'uniform','value':1.}}}}});src.prepare_scene(s);e=s.emitters()[0]
rng=np.random.default_rng(8303);gamma=rng.uniform(0,89.9,10000);phi=rng.uniform(0,360,10000);g=np.deg2rad(gamma);c=np.deg2rad(phi);v=np.column_stack([np.sin(g)*np.cos(c),np.sin(g)*np.sin(c),-np.cos(g)])
actual=np.asarray(e.factor(mi.Vector3f(*[mi.Float(x) for x in v.T])))*np.cos(g);expected=p.shape(-v)*p.maximum/p.values[0,0];err=np.max(np.abs(actual-expected));print('GPU_vs_IES_interp_max_abs_ratio',err);assert err<2e-4
print('IES_absolute_flux_lm',flux,'SPD_visible_flux_lm',spdlm,'nadir_cd',p.values[0,0]);assert abs(flux-328.666)<.01 and abs(spdlm-329.327)<.01
