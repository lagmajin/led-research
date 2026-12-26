"""NumPy/CUDA checks for directional window and irradiance sampling."""
from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'))
import numpy as np
import mitsuba as mi,drjit as dr
import office_directional_window as ow
mi.set_variant('cuda_ad_spectral');ow.register(mi)
scene=mi.load_dict({'type':'scene','sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[0,0,3],target=[0,0,0],up=[0,1,0]),'film':{'type':'hdrfilm','width':4,'height':4}},'floor':{'type':'rectangle','bsdf':{'type':'diffuse'}},'sky':{'type':'office_directional_window','nested_emitter':{'type':'constant','radiance':{'type':'uniform','value':1}}}});ow.prepare_scene(scene);e=scene.emitters()[0]
theta=np.array([0.,3.,10.,20.,30.,40.,50.,60.,70.,80.,89.]);r=np.deg2rad(theta);n=np.array([-1.,.01396,0.]);n/=np.linalg.norm(n);w=np.column_stack((n[0]*np.cos(r),n[1]*np.cos(r),np.sin(r)));got=np.asarray(e.factor(mi.Vector3f(mi.Float(w[:,0]),mi.Float(w[:,1]),mi.Float(w[:,2]))));expected=ow.transmittance(theta)/ow.transmittance(0)
print('angle_deg',theta);print('input_ratios',expected);print('GPU_ratios',got);print('max_abs_gpu_error',np.max(abs(got-expected)));assert np.max(abs(got-expected))<1e-6
rng=np.random.default_rng(7101);count=200000;u=rng.random((2,count),dtype=np.float32);it=dr.zeros(mi.Interaction3f,count);it.p=mi.Point3f(0,0,0);it.wavelengths=mi.Spectrum(500)
ds,weight=e.sample_direction(it,mi.Point2f(mi.Float(u[0]),mi.Float(u[1])),True);d=np.asarray(ds.d);val=np.asarray(weight)[0]*np.maximum(d[2],0);m=val.mean();se=val.std(ddof=1)/np.sqrt(count)
v=rng.random((2,1000000));z=v[0];phi=2*np.pi*v[1];xy=np.sqrt(1-z*z);direction=np.column_stack((xy*np.cos(phi),xy*np.sin(phi),z));cos=np.abs(direction@n);angles=np.rad2deg(np.arccos(np.clip(cos,0,1)));q=2*np.pi*ow.transmittance(angles)/ow.transmittance(0)*z;ref=q.mean();se_ref=q.std(ddof=1)/np.sqrt(len(q));print('gpu_uniform_sphere_irradiance',m,'stderr',se,'independent_uniform_hemi',ref,'stderr',se_ref);assert abs(m-ref)<5*np.hypot(se,se_ref)
print('samples',count,'reference_samples',len(q),'seed',7101,'passed')
# Geographic coordinates: CAD +X east, +Y north, outward glazing (-1, .01396, 0).
sun=np.array([-.7424038765,-.3461886131,.5735764364]);sun/=np.linalg.norm(sun)
lat=np.deg2rad(47.2640926);az=np.degrees(np.arctan2(sun[0],sun[1]))%360;alt=np.degrees(np.arcsin(sun[2]));dec=np.degrees(np.arcsin(np.sin(lat)*sun[2]+np.cos(lat)*sun[1]));normal=np.array([-1.,.01396,0.]);normal/=np.linalg.norm(normal);waz=np.degrees(np.arctan2(normal[0],normal[1]))%360;inc=np.degrees(np.arccos(np.dot(sun,normal)))
assert abs(az-245)<1e-7 and abs(alt-35)<1e-7 and abs(dec)<23.44 and abs(waz-270.8)<.01
print('solar_azimuth',az,'solar_altitude',alt,'compatible_declination',dec,'window_azimuth',waz,'incidence_deg',inc,'visible_tau',ow.transmittance(inc),'relative_tau',ow.transmittance(inc)/ow.transmittance(0))
